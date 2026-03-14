import torch
import torch.nn as nn
from torchvision import transforms
from PIL import Image
import numpy as np
import argparse
import os
from glob import glob
import time

from models import DiT_models
from diffusion import create_diffusion
from diffusers.models import AutoencoderKL


# ==========================================
# 1. 核心修复：对齐训练时的预处理逻辑
# ==========================================
def preprocess_image(pil_img, target_size=256):
    """
    完全复刻 train.py 中 pad_image 的逻辑：
    1. 保持比例缩放
    2. 左上角对齐补黑边
    3. 输出固定为 target_size x target_size
    """
    w, h = pil_img.size
    scale = target_size / max(w, h)
    new_w, new_h = int(w * scale), int(h * scale)

    # 1. Resize (使用 Bicubic，与训练一致)
    resized_img = pil_img.resize((new_w, new_h), resample=Image.BICUBIC)

    # 2. Pad (补黑边，左上角对齐，与训练一致)
    new_img = Image.new("RGB", (target_size, target_size), (0, 0, 0))
    new_img.paste(resized_img, (0, 0))

    # 3. 生成 Mask (告诉模型哪里是有效像素)
    # 0=Padding, 1=Valid
    pixel_mask = np.zeros((target_size, target_size), dtype=np.float32)
    pixel_mask[:new_h, :new_w] = 1.0

    # 记录原始有效尺寸，用于后期还原
    info = {
        "new_w": new_w,
        "new_h": new_h,
        "orig_w": w,
        "orig_h": h
    }

    return new_img, torch.from_numpy(pixel_mask), info


def postprocess_image(pil_img, info):
    """
    后处理：裁剪掉补的黑边 -> 缩放回原始尺寸
    """
    # 1. Crop (切掉训练时补的黑边)
    # 有效区域是 [0, 0, new_w, new_h]
    valid_area = pil_img.crop((0, 0, info['new_w'], info['new_h']))

    # 2. Resize Back (还原回原始分辨率)
    # 使用 Bicubic 还原，保证平滑
    final_img = valid_area.resize((info['orig_w'], info['orig_h']), resample=Image.BICUBIC)

    return final_img

def prepare_sampling_start(diffusion, cond_latent, use_img2img, strength, device):
    T = diffusion.num_timesteps
    if (not use_img2img) or strength <= 0:
        return torch.randn_like(cond_latent), None  # start_t=None => original behavior

    strength = float(strength)
    strength = max(0.0, min(1.0, strength))
    t_start = int(round(strength * (T - 1)))
    t_start = max(0, min(T - 1, t_start))

    t = torch.full((cond_latent.shape[0],), t_start, device=device, dtype=torch.long)
    noise = torch.randn_like(cond_latent)
    x_tstart = diffusion.q_sample(cond_latent, t, noise=noise)
    return x_tstart, t_start

# ==========================================
# 2. 推理主逻辑
# ==========================================
def infer(args):
    torch.set_grad_enabled(False)
    device = "cuda" if torch.cuda.is_available() else "cpu"

    # --- Load Models ---
    print(f"Loading VAE ({args.vae})...")
    # 确保路径正确，如果你的环境里路径不同请修改
    vae_path = "/opt/wangzhiwei/projects/DiT/pretrained_models/sd-vae-ft-ema"
    vae = AutoencoderKL.from_pretrained(vae_path).to(device)

    print(f"Loading DiT model ({args.model})...")

    # 动态计算 Latent Size，确保与 args.image_size 对应
    latent_size = args.image_size // 8

    model = DiT_models[args.model](
        input_size=latent_size,
        in_channels=8,
        learn_sigma=False
    ).to(device)

    # Load Weights
    print(f"Loading Checkpoint: {args.checkpoint}")
    state_dict = torch.load(args.checkpoint, map_location=device, weights_only=False)  # weights_only=False based on your code
    if "ema" in state_dict:
        model.load_state_dict(state_dict["ema"])
    elif "model" in state_dict:
        model.load_state_dict(state_dict["model"])
    model.eval()

    diffusion = create_diffusion(str(args.num_sampling_steps), learn_sigma=False)

    # --- Setup Data ---
    os.makedirs(args.output_dir, exist_ok=True)
    input_files = sorted(glob(os.path.join(args.input_dir, "*.*")))
    print(f"Found {len(input_files)} images.")

    transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5])
    ])

    # --- Warmup ---
    # 修复：Warmup 的尺寸必须和 args.image_size 一致
    print("\n🔥 Warming up GPU...")
    with torch.no_grad():
        w_latent = args.image_size // 8
        dummy_cond = torch.randn(1, 4, w_latent, w_latent).to(device)
        dummy_z = torch.randn(1, 4, w_latent, w_latent).to(device)

        # 计算 Token Mask (patch_size=2)
        patch_size = 2
        num_tokens = (w_latent // patch_size) ** 2
        dummy_mask = torch.ones(1, num_tokens).to(device)

        def dummy_model_fn(x_t, t, **kwargs):
            out = model(x_t, t, condition=dummy_cond, attention_mask=dummy_mask)
            if out.shape[1] == 8: out, _ = torch.split(out, 4, dim=1)
            return out

        diffusion.p_sample_loop(
            dummy_model_fn, dummy_z.shape, dummy_z,
            clip_denoised=False, model_kwargs={'cond': dummy_cond, 'mask': dummy_mask},
            progress=False, device=device
        )
    print("✅ Warmup done.\n")

    latencies = []
    print(f"🚀 Starting Inference...")

    for i, img_path in enumerate(input_files):
        filename = os.path.basename(img_path)
        raw_img = Image.open(img_path).convert("RGB")

        # --- A. Preprocess (关键修复：对齐训练逻辑) ---
        # 1. 缩放+补边到 target_size (例如 256)
        padded_img, pixel_mask, info = preprocess_image(raw_img, target_size=args.image_size)

        # 2. To Tensor
        x = transform(padded_img).unsqueeze(0).to(device)
        # pixel_mask = pixel_mask.unsqueeze(0).to(device)  # [1, 1, H, W]
        pixel_mask = pixel_mask.unsqueeze(0).unsqueeze(0).to(device)

        # --- B. Inference Timing Start ---
        if torch.cuda.is_available(): torch.cuda.synchronize()
        start_time = time.time()

        # --- C. Encode Condition ---
        cond_latent = vae.encode(x).latent_dist.mode().mul_(0.18215)

        # --- D. Prepare Mask ---
        # Pixel -> Latent (1/8)
        latent_mask = torch.nn.functional.interpolate(pixel_mask, scale_factor=0.125, mode='nearest')

        # Latent -> Token (1/patch_size)
        # 注意：这里的 patch_size 必须和模型一致，DiT-B/2 是 2
        patch_size = 2
        token_mask = torch.nn.functional.interpolate(latent_mask, scale_factor=1 / patch_size, mode='nearest')
        attention_mask = token_mask.flatten(2).squeeze(1)  # [1, L]

        # --- E. Sampling ---
        def model_fn(x_t, t, **kwargs):
            out = model(x_t, t, condition=kwargs['cond'], attention_mask=kwargs['mask'])
            if out.shape[1] == 8: out, _ = torch.split(out, 4, dim=1)
            return out

        x_start, start_t = prepare_sampling_start(diffusion, cond_latent, args.use_img2img, args.strength, device)

        samples = diffusion.p_sample_loop(
            model_fn, x_start.shape, noise=x_start,
            clip_denoised=False,
            model_kwargs=dict(cond=cond_latent, mask=attention_mask),
            progress=False, device=device,
            start_t=start_t
        )

        # --- F. Decode ---
        samples = samples / 0.18215
        samples = vae.decode(samples).sample
        samples = (samples / 2 + 0.5).clamp(0, 1)
        samples = samples.cpu().permute(0, 2, 3, 1).numpy()[0]

        # --- G. Timing End ---
        if torch.cuda.is_available(): torch.cuda.synchronize()
        end_time = time.time()

        duration = end_time - start_time
        latencies.append(duration)
        fps = 1.0 / duration
        print(f"[{i + 1}/{len(input_files)}] {filename} | Time: {duration:.4f}s | Speed: {fps:.2f} FPS")

        # --- H. Postprocess (关键修复：还原尺寸) ---
        result_pil = Image.fromarray((samples * 255).astype(np.uint8))

        # 核心：把 256x256 的图还原回原始尺寸 (比如 800x600)
        final_img = postprocess_image(result_pil, info)

        save_path = os.path.join(args.output_dir, filename)
        final_img.save(save_path)

    # Statistics
    if len(latencies) > 0:
        avg_latency = sum(latencies) / len(latencies)
        print(f"\nAvg Latency: {avg_latency:.4f}s | Avg FPS: {1.0 / avg_latency:.2f}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", type=str, default="DiT-B/2")
    parser.add_argument("--vae", type=str, default="ema")
    parser.add_argument("--checkpoint", type=str, required=True, help="Path to checkpoint")
    parser.add_argument("--input-dir", type=str, required=True, help="Input images folder")
    parser.add_argument("--output-dir", type=str, default="inference_results")
    parser.add_argument("--num-sampling-steps", type=int, default=250)
    # 【重要】默认值必须和训练时一致 (例如 256)
    parser.add_argument("--image-size", type=int, default=256)
    parser.add_argument("--use-img2img", action="store_true",
                        help="Enable img2img-style sampling (start from noisy marked latent).")
    parser.add_argument("--strength", type=float, default=0.6,
                        help="Img2img strength in [0,1]. Used only when --use-img2img is set.")
    args = parser.parse_args()
    infer(args)