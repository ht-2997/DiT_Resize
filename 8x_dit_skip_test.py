import argparse
import os
import sys
import time
from glob import glob

import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from torchvision import transforms
from tqdm import tqdm

# Add project root to import path.
sys.path.insert(0, os.path.dirname(__file__))

from diffusion import create_diffusion
from models import DiT_models

# "8x" is not a valid Python package token in dotted imports, so import by path.
skip_vae_dir = os.path.join(os.path.dirname(__file__), "vae", "8x")
if skip_vae_dir not in sys.path:
    sys.path.insert(0, skip_vae_dir)
from OptimalSkipVAE_8x import OptimalSkipVAE


def preprocess_image(pil_img, target_size=256):
    w, h = pil_img.size
    scale = target_size / max(w, h)
    new_w, new_h = int(w * scale), int(h * scale)

    resized_img = pil_img.resize((new_w, new_h), resample=Image.BICUBIC)

    new_img = Image.new("RGB", (target_size, target_size), (0, 0, 0))
    new_img.paste(resized_img, (0, 0))

    pixel_mask = np.zeros((target_size, target_size), dtype=np.float32)
    pixel_mask[:new_h, :new_w] = 1.0

    info = {
        "new_w": new_w,
        "new_h": new_h,
        "orig_w": w,
        "orig_h": h,
    }
    return new_img, torch.from_numpy(pixel_mask), info


def postprocess_image(pil_img, info):
    valid_area = pil_img.crop((0, 0, info["new_w"], info["new_h"]))
    final_img = valid_area.resize((info["orig_w"], info["orig_h"]), resample=Image.BICUBIC)
    return final_img


def gaussian_window(window_size, sigma):
    gauss = torch.tensor([np.exp(-(x - window_size // 2) ** 2 / float(2 * sigma**2)) for x in range(window_size)])
    return gauss / gauss.sum()


def create_window(window_size, channel):
    _1d = gaussian_window(window_size, 1.5).unsqueeze(1)
    _2d = _1d.mm(_1d.t()).float().unsqueeze(0).unsqueeze(0)
    window = _2d.expand(channel, 1, window_size, window_size).contiguous()
    return window


def calculate_ssim(img1, img2, window_size=11, mask=None):
    if img1.dim() == 3:
        img1 = img1.unsqueeze(0)
    if img2.dim() == 3:
        img2 = img2.unsqueeze(0)

    img1 = (img1 / 2 + 0.5).clamp(0, 1)
    img2 = (img2 / 2 + 0.5).clamp(0, 1)

    channel = img1.size(1)
    window = create_window(window_size, channel).to(img1.device).type_as(img1)

    mu1 = F.conv2d(img1, window, padding=window_size // 2, groups=channel)
    mu2 = F.conv2d(img2, window, padding=window_size // 2, groups=channel)

    mu1_sq, mu2_sq = mu1.pow(2), mu2.pow(2)
    mu1_mu2 = mu1 * mu2

    sigma1_sq = F.conv2d(img1 * img1, window, padding=window_size // 2, groups=channel) - mu1_sq
    sigma2_sq = F.conv2d(img2 * img2, window, padding=window_size // 2, groups=channel) - mu2_sq
    sigma12 = F.conv2d(img1 * img2, window, padding=window_size // 2, groups=channel) - mu1_mu2

    c1, c2 = 0.01**2, 0.03**2
    ssim_map = ((2 * mu1_mu2 + c1) * (2 * sigma12 + c2)) / ((mu1_sq + mu2_sq + c1) * (sigma1_sq + sigma2_sq + c2))

    if mask is not None:
        mask_expanded = mask.expand_as(ssim_map)
        valid_pixels = mask_expanded.sum()
        if valid_pixels > 0:
            return ((ssim_map * mask_expanded).sum() / valid_pixels).item()
        return 1.0

    return ssim_map.mean().item()


def visualize_comparison(input_img, output_img, save_path, global_ssim=None, mark_ssim=None):
    fig, axes = plt.subplots(1, 2, figsize=(12, 6))

    axes[0].imshow(input_img)
    axes[0].set_title("Input (With Mark)", fontsize=14)
    axes[0].axis("off")

    axes[1].imshow(output_img)
    title = "Output (Skip-Fused)"
    if global_ssim is not None and mark_ssim is not None:
        title += f"\nGlobal SSIM: {global_ssim:.4f} | Mark SSIM: {mark_ssim:.4f}"
    axes[1].set_title(title, fontsize=14)
    axes[1].axis("off")

    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close()


def infer(args):
    torch.set_grad_enabled(False)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Using device: {device}")

    print(f"Loading 8x SkipVAE base model from: {args.vae_path}")
    skip_vae = OptimalSkipVAE(args.vae_path, device=device, weighted_dit=args.weighted_dit)
    skip_vae.eval()

    if args.skip_weights and os.path.exists(args.skip_weights):
        skip_vae.load_weights(args.skip_weights)
    else:
        print(f"[warn] skip weights not found, continue with randomly initialized fusion layers: {args.skip_weights}")

    print(f"Loading DiT model ({args.model})")
    latent_size = args.image_size // 8
    print(f"  Image size: {args.image_size}, Latent size: {latent_size}")

    model = DiT_models[args.model](
        input_size=latent_size,
        in_channels=8,  # condition(4) + latent(4)
        learn_sigma=False,
    ).to(device)

    print(f"Loading DiT checkpoint: {args.checkpoint}")
    state_dict = torch.load(args.checkpoint, map_location=device, weights_only=False)
    if "ema" in state_dict:
        model.load_state_dict(state_dict["ema"])
    elif "model" in state_dict:
        model.load_state_dict(state_dict["model"])
    else:
        model.load_state_dict(state_dict)
    model.eval()

    diffusion = create_diffusion(str(args.num_sampling_steps), learn_sigma=False)

    os.makedirs(args.output_dir, exist_ok=True)
    vis_dir = os.path.join(args.output_dir, "vis")
    os.makedirs(vis_dir, exist_ok=True)

    if os.path.isdir(args.input):
        input_files = sorted(glob(os.path.join(args.input, "*.*")))
    else:
        input_files = [args.input]

    print(f"Found {len(input_files)} images to process.")

    transform = transforms.Compose(
        [
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5]),
        ]
    )

    latencies = []
    print("\nStarting 8x DiT + SkipVAE inference...")

    for idx, img_path in enumerate(tqdm(input_files)):
        filename = os.path.basename(img_path)
        name, _ = os.path.splitext(filename)
        raw_img = Image.open(img_path).convert("RGB")

        padded_img, pixel_mask, info = preprocess_image(raw_img, target_size=args.image_size)
        x = transform(padded_img).unsqueeze(0).to(device)
        pixel_mask = pixel_mask.unsqueeze(0).unsqueeze(0).to(device)

        x_clean = None
        mask = None
        if args.clean_dir and os.path.exists(args.clean_dir):
            clean_path = os.path.join(args.clean_dir, filename)
            if os.path.exists(clean_path):
                clean_img = Image.open(clean_path).convert("RGB")
                padded_clean, _, _ = preprocess_image(clean_img, target_size=args.image_size)
                x_clean = transform(padded_clean).unsqueeze(0).to(device)
                diff = torch.abs(x_clean - x)
                mask = (diff.sum(dim=1, keepdim=True) > 0.1).float()

        if torch.cuda.is_available():
            torch.cuda.synchronize()
        start_time = time.time()

        with torch.no_grad():
            cond_latent = skip_vae.vae.encode(x).latent_dist.mode().mul_(args.mul_num)

            latent_mask = F.interpolate(pixel_mask, size=cond_latent.shape[-2:], mode="nearest")
            patch_size = model.patch_size if hasattr(model, "patch_size") else 2
            token_h = cond_latent.shape[-2] // patch_size
            token_w = cond_latent.shape[-1] // patch_size
            token_mask = F.interpolate(latent_mask, size=(token_h, token_w), mode="nearest")
            attention_mask = token_mask.flatten(2).squeeze(1)

            def model_fn(x_t, t, **kwargs):
                out = model(x_t, t, condition=kwargs["cond"], attention_mask=kwargs["mask"])
                if out.shape[1] == 8:
                    out, _ = torch.split(out, 4, dim=1)
                return out

            z = torch.randn_like(cond_latent)
            samples = diffusion.p_sample_loop(
                model_fn,
                z.shape,
                z,
                clip_denoised=False,
                model_kwargs=dict(cond=cond_latent, mask=attention_mask),
                progress=False,
                device=device,
            )

            samples = samples / args.mul_num
            alpha = None if args.alpha < 0 else args.alpha
            samples = skip_vae(x, samples, alpha=alpha)

            global_ssim, mark_ssim = None, None
            if args.calculate_ssim and x_clean is not None:
                global_ssim = calculate_ssim(x_clean, samples)
                mark_ssim = calculate_ssim(x_clean, samples, mask=mask)

            samples = (samples / 2 + 0.5).clamp(0, 1)
            samples_np = samples.cpu().permute(0, 2, 3, 1).numpy()[0]

        if torch.cuda.is_available():
            torch.cuda.synchronize()
        end_time = time.time()

        duration = end_time - start_time
        latencies.append(duration)

        result_pil = Image.fromarray((samples_np * 255).astype(np.uint8))
        final_img = postprocess_image(result_pil, info)

        vis_path = os.path.join(vis_dir, f"{name}_comparison.png")
        visualize_comparison(raw_img, final_img, vis_path, global_ssim, mark_ssim)

        save_path = os.path.join(args.output_dir, filename)
        final_img.save(save_path)

        if global_ssim is not None:
            print(
                f"[{idx + 1}/{len(input_files)}] {filename} | Time: {duration:.4f}s | "
                f"Global SSIM: {global_ssim:.4f} | Mark SSIM: {mark_ssim:.4f}"
            )
        else:
            print(f"[{idx + 1}/{len(input_files)}] {filename} | Time: {duration:.4f}s")

    if latencies:
        avg_latency = sum(latencies) / len(latencies)
        print("\nInference complete.")
        print(f"Avg Latency: {avg_latency:.4f}s | Avg FPS: {1.0 / avg_latency:.2f}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="8x VAE DiT Inference with SkipVAE Fusion and Visualization")

    parser.add_argument("--input", type=str, default="./example/marked", help="Input image path or directory")
    parser.add_argument(
        "--clean-dir",
        type=str,
        default="./example/clean",
        help="Directory containing clean ground truth images for SSIM calculation",
    )
    parser.add_argument("--output-dir", type=str, default="./vis/8x_skip", help="Output directory for results")
    parser.add_argument("--vae-path", type=str, default="./vae/sd-vae", help="Path to 8x base VAE")
    parser.add_argument(
        "--skip-weights",
        type=str,
        default="./vae/orig/skip_vae_best.pt",
        help="Path to skip fusion weights (supports partial loading)",
    )
    parser.add_argument(
        "--checkpoint",
        type=str,
        default="./DiT_ckpt/dit_b_epoch_2000.pt",
        help="Path to DiT checkpoint",
    )
    parser.add_argument("--model", type=str, default="DiT-B/2", help="DiT model architecture")
    parser.add_argument("--image-size", type=int, default=512, help="Input image size")
    parser.add_argument("--num-sampling-steps", type=int, default=100, help="Number of diffusion sampling steps")
    parser.add_argument("--mul-num", type=float, default=0.18215, help="Latent scaling factor")
    parser.add_argument(
        "--alpha",
        type=float,
        default=-1.0,
        help="Override alpha in [0, 1]. Use negative value to keep learned alpha from weights.",
    )

    parser.add_argument("--weighted-dit", dest="weighted_dit", action="store_true", help="Enable weighted DiT blending")
    parser.add_argument("--no-weighted-dit", dest="weighted_dit", action="store_false", help="Disable weighted DiT blending")
    parser.set_defaults(weighted_dit=True)

    parser.add_argument("--calculate-ssim", dest="calculate_ssim", action="store_true", help="Calculate SSIM")
    parser.add_argument("--no-calculate-ssim", dest="calculate_ssim", action="store_false", help="Skip SSIM")
    parser.set_defaults(calculate_ssim=True)

    args = parser.parse_args()
    infer(args)
