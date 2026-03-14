import os
import sys
from glob import glob

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from tqdm import tqdm
import matplotlib.pyplot as plt

# Add vae dir to path
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "vae"))

from models import DiT_models
from diffusion import create_diffusion
from torchvision import transforms
from vae.OptimalSkipVAE_orig_alpha import OptimalSkipVAE

# Fixed config
INPUT_PATH = "./example/marked"
CLEAN_DIR = "./example/clean"
OUTPUT_DIR = "./vis/inference_results_gt"
CHECKPOINT = "./DiT_ckpt/epoch_1000.pt"
VAE_PATH = "./vae/mri_vae"
SKIP_WEIGHTS = "./vae/orig/skip_vae_best_orig.pt"
MODEL_NAME = "DiT-S/2"
IMAGE_SIZE = 1024
VAE_SCALE_FACTOR = 4
MUL_NUM = 1.551750
NUM_SAMPLING_STEPS = 10
GT_THRESHOLD = 0.1
GT_DILATE_KERNEL = 1  # 不扩张，使用真实 diff 区域
FORWARD_ALPHA = 0.03
POST_BLEND = False


def gaussian_window(window_size, sigma):
    gauss = torch.Tensor([np.exp(-(x - window_size // 2) ** 2 / float(2 * sigma**2)) for x in range(window_size)])
    return gauss / gauss.sum()


def create_window(window_size, channel):
    _1d = gaussian_window(window_size, 1.5).unsqueeze(1)
    _2d = _1d.mm(_1d.t()).float().unsqueeze(0).unsqueeze(0)
    return _2d.expand(channel, 1, window_size, window_size).contiguous()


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

    mu1_sq, mu2_sq, mu1_mu2 = mu1.pow(2), mu2.pow(2), mu1 * mu2

    sigma1_sq = F.conv2d(img1 * img1, window, padding=window_size // 2, groups=channel) - mu1_sq
    sigma2_sq = F.conv2d(img2 * img2, window, padding=window_size // 2, groups=channel) - mu2_sq
    sigma12 = F.conv2d(img1 * img2, window, padding=window_size // 2, groups=channel) - mu1_mu2

    c1, c2 = 0.01**2, 0.03**2
    ssim_map = ((2 * mu1_mu2 + c1) * (2 * sigma12 + c2)) / (
        (mu1_sq + mu2_sq + c1) * (sigma1_sq + sigma2_sq + c2)
    )

    if mask is not None:
        mask_expanded = mask.expand_as(ssim_map)
        valid = mask_expanded.sum()
        if valid > 0:
            return ((ssim_map * mask_expanded).sum() / valid).item()
        return 1.0

    return ssim_map.mean().item()


def preprocess_image(pil_img, target_size=1024):
    w, h = pil_img.size
    scale = target_size / max(w, h)
    new_w, new_h = int(w * scale), int(h * scale)
    resized = pil_img.resize((new_w, new_h), resample=Image.BICUBIC)
    new_img = Image.new("RGB", (target_size, target_size), (0, 0, 0))
    new_img.paste(resized, (0, 0))
    pixel_mask = np.zeros((target_size, target_size), dtype=np.float32)
    pixel_mask[:new_h, :new_w] = 1.0
    info = {"new_w": new_w, "new_h": new_h, "orig_w": w, "orig_h": h}
    return new_img, torch.from_numpy(pixel_mask), info


def postprocess_image(pil_img, info):
    valid_area = pil_img.crop((0, 0, info["new_w"], info["new_h"]))
    return valid_area.resize((info["orig_w"], info["orig_h"]), resample=Image.BICUBIC)


def build_gt_mark_mask(x_clean, x_marked, threshold, pixel_mask=None):
    """构建真实的 mark mask，不使用扩张"""
    diff = torch.abs(x_clean - x_marked)
    mark = (diff.sum(dim=1, keepdim=True) > threshold).float()
    if pixel_mask is not None:
        mark = mark * pixel_mask
    return mark


def visualize_comparison(
    input_img,
    output_img,
    mask_img,
    base_img,
    residual_img,
    save_path,
    global_ssim=None,
    mark_ssim=None,
    base_global_ssim=None,
    base_mark_ssim=None,
    mask_mean=None,
):
    fig, axes = plt.subplots(1, 5, figsize=(30, 6))

    axes[0].imshow(input_img)
    axes[0].set_title("Input (With Mark)", fontsize=14)
    axes[0].axis("off")

    axes[1].imshow(base_img)
    base_title = "Base Image (GT Mask)"
    if base_global_ssim is not None and base_mark_ssim is not None:
        base_title += f"\nGlobal SSIM: {base_global_ssim:.4f} | Mark SSIM: {base_mark_ssim:.4f}"
    axes[1].set_title(base_title, fontsize=14)
    axes[1].axis("off")

    axes[2].imshow(output_img)
    title = "Output (GT Mask)"
    if global_ssim is not None and mark_ssim is not None:
        title += f"\nGlobal SSIM: {global_ssim:.4f} | Mark SSIM: {mark_ssim:.4f}"
    axes[2].set_title(title, fontsize=14)
    axes[2].axis("off")

    axes[3].imshow(residual_img)
    axes[3].set_title("Fusion Residual", fontsize=14)
    axes[3].axis("off")

    axes[4].imshow(mask_img, cmap="gray", vmin=0, vmax=255)
    mask_title = "GT Mask (Mark=White)"
    if mask_mean is not None:
        mask_title += f"\nmean={mask_mean:.4f}"
    axes[4].set_title(mask_title, fontsize=14)
    axes[4].axis("off")

    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close()


def inference_single_image(model, skip_vae, diffusion, input_path, clean_path, device):
    input_img = Image.open(input_path).convert("RGB")
    padded_img, pixel_mask, info = preprocess_image(input_img, target_size=IMAGE_SIZE)

    transform = transforms.Compose(
        [
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5]),
        ]
    )
    x_1024 = transform(padded_img).unsqueeze(0).to(device)
    pixel_mask = pixel_mask.unsqueeze(0).unsqueeze(0).to(device)

    if not clean_path or not os.path.exists(clean_path):
        raise RuntimeError("Clean image required for GT mask testing.")

    clean_img = Image.open(clean_path).convert("RGB")
    padded_clean, _, _ = preprocess_image(clean_img, target_size=IMAGE_SIZE)
    x_clean = transform(padded_clean).unsqueeze(0).to(device)

    if hasattr(skip_vae.vae, "dtype"):
        target_dtype = skip_vae.vae.dtype
        x_1024 = x_1024.to(target_dtype)
        x_clean = x_clean.to(target_dtype)
        pixel_mask = pixel_mask.to(target_dtype)

    with torch.no_grad():
        skip_vae.eval()
        x_512 = F.interpolate(x_1024, size=(512, 512), mode="bilinear", align_corners=False)
        cond_latent = skip_vae.vae.encode(x_512).latent_dist.mode().mul_(MUL_NUM)

        b, c, h_lat, w_lat = cond_latent.shape
        latent_mask = torch.nn.functional.interpolate(pixel_mask, size=(h_lat, w_lat), mode="nearest")
        patch_size = model.patch_size if hasattr(model, "patch_size") else 2
        h_token, w_token = h_lat // patch_size, w_lat // patch_size
        token_mask = torch.nn.functional.interpolate(latent_mask, size=(h_token, w_token), mode="nearest")
        attention_mask = token_mask.flatten(2).squeeze(1)

        z = torch.randn_like(cond_latent)

        def model_fn(x_t, t, **kwargs):
            out = model(x_t, t, condition=kwargs["cond"], attention_mask=kwargs["mask"])
            if out.shape[1] == 8:
                out, _ = torch.split(out, 4, dim=1)
            return out

        samples = diffusion.p_sample_loop(
            model_fn,
            z.shape,
            z,
            clip_denoised=False,
            model_kwargs=dict(cond=cond_latent, mask=attention_mask),
            progress=True,
            device=device,
        )
        samples = samples / MUL_NUM

        vae_decoded_512 = skip_vae.vae.decode(samples).sample
        vae_decoded_1024 = F.interpolate(vae_decoded_512, size=(IMAGE_SIZE, IMAGE_SIZE), mode="bilinear", align_corners=False)

        gt_mark_mask = build_gt_mark_mask(
            x_clean, x_1024, GT_THRESHOLD, pixel_mask=pixel_mask
        )
        gt_bg_mask = 1.0 - gt_mark_mask

        weight_vae = 1.0 - (1.0 - FORWARD_ALPHA) * gt_bg_mask
        mark_generated = vae_decoded_1024 * weight_vae
        bg_preserved = x_1024 * gt_bg_mask
        base_image = bg_preserved + mark_generated

        fused_input = torch.cat([mark_generated, bg_preserved], dim=1)
        fused_residual = skip_vae.fusion_block(fused_input)
        output = base_image + fused_residual

        if POST_BLEND:
            output = x_1024 * (1.0 - gt_mark_mask) + output * gt_mark_mask

        global_ssim = calculate_ssim(x_clean, output)
        mark_ssim = calculate_ssim(x_clean, output, mask=gt_mark_mask)
        base_global_ssim = calculate_ssim(x_clean, base_image)
        base_mark_ssim = calculate_ssim(x_clean, base_image, mask=gt_mark_mask)

        mask_mean = gt_mark_mask.mean().item()
        weight_mean = weight_vae.mean().item()
        weight_min = weight_vae.min().item()
        weight_max = weight_vae.max().item()
        residual_abs = fused_residual.abs().mean().item()

        output_np = (output / 2 + 0.5).clamp(0, 1).cpu().permute(0, 2, 3, 1).numpy()[0]
        base_np = (base_image / 2 + 0.5).clamp(0, 1).cpu().permute(0, 2, 3, 1).numpy()[0]
        residual_np = (fused_residual / 2 + 0.5).clamp(0, 1).cpu().permute(0, 2, 3, 1).numpy()[0]

        output_pil = postprocess_image(Image.fromarray((output_np * 255).astype(np.uint8)), info)
        base_pil = postprocess_image(Image.fromarray((base_np * 255).astype(np.uint8)), info)
        residual_pil = postprocess_image(Image.fromarray((residual_np * 255).astype(np.uint8)), info)

        gt_mask_np = gt_mark_mask.squeeze(0).squeeze(0).cpu().numpy()
        gt_mask_pil = postprocess_image(Image.fromarray((gt_mask_np * 255).astype(np.uint8), mode="L"), info)

    return (
        input_img,
        output_pil,
        base_pil,
        residual_pil,
        gt_mask_pil,
        global_ssim,
        mark_ssim,
        base_global_ssim,
        base_mark_ssim,
        mask_mean,
        weight_mean,
        weight_min,
        weight_max,
        residual_abs,
    )


def main():
    torch.set_grad_enabled(False)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Using device: {device}")

    os.makedirs(OUTPUT_DIR, exist_ok=True)
    vis_dir = os.path.join(OUTPUT_DIR, "vis")
    os.makedirs(vis_dir, exist_ok=True)

    print("Loading models...")
    print(f"  Loading OptimalSkipVAE (alpha) from {VAE_PATH}...")
    skip_vae = OptimalSkipVAE(VAE_PATH, device=device)
    if SKIP_WEIGHTS and os.path.exists(SKIP_WEIGHTS):
        print(f"  Loading skip weights from {SKIP_WEIGHTS}...")
        skip_vae.load_weights(SKIP_WEIGHTS)

    latent_size = IMAGE_SIZE // VAE_SCALE_FACTOR
    model = DiT_models[MODEL_NAME](input_size=latent_size, in_channels=8, learn_sigma=False).to(device)
    ckpt = torch.load(CHECKPOINT, map_location=device, weights_only=False)
    state_dict = ckpt["ema"] if "ema" in ckpt else ckpt["model"]
    model.load_state_dict(state_dict)
    model.eval()

    diffusion = create_diffusion(str(NUM_SAMPLING_STEPS), learn_sigma=False)

    if os.path.isdir(INPUT_PATH):
        input_files = sorted(glob(os.path.join(INPUT_PATH, "*.*")))
    else:
        input_files = [INPUT_PATH]

    print(f"Found {len(input_files)} images to process")
    print(
        f"GT mask: threshold={GT_THRESHOLD}, no dilation (exact diff) | "
        f"alpha={FORWARD_ALPHA} | post_blend={POST_BLEND}"
    )

    for input_path in tqdm(input_files):
        filename = os.path.basename(input_path)
        name, ext = os.path.splitext(filename)
        clean_path = os.path.join(CLEAN_DIR, filename) if CLEAN_DIR else None

        try:
            (
                input_img,
                output_img,
                base_img,
                residual_img,
                gt_mask_img,
                global_ssim,
                mark_ssim,
                base_global_ssim,
                base_mark_ssim,
                mask_mean,
                weight_mean,
                weight_min,
                weight_max,
                residual_abs,
            ) = inference_single_image(model, skip_vae, diffusion, input_path, clean_path, device)

            vis_path = os.path.join(vis_dir, f"{name}_comparison.png")
            visualize_comparison(
                input_img,
                output_img,
                gt_mask_img,
                base_img,
                residual_img,
                vis_path,
                global_ssim,
                mark_ssim,
                base_global_ssim,
                base_mark_ssim,
                mask_mean=mask_mean,
            )

            gt_mask_path = os.path.join(OUTPUT_DIR, f"{name}_gt_mask.png")
            gt_mask_img.save(gt_mask_path)

            output_path = os.path.join(OUTPUT_DIR, f"{name}_cleaned{ext}")
            output_img.save(output_path)

            print(f"Processed: {filename}")
            print(f"  Mask mean: {mask_mean:.4f}")
            print(f"  Weight VAE: mean={weight_mean:.4f}, min={weight_min:.4f}, max={weight_max:.4f}")
            print(f"  Residual abs mean: {residual_abs:.6f}")
            print(f"  Output SSIM: global={global_ssim:.4f}, mark={mark_ssim:.4f}")
            print(f"  Base SSIM:   global={base_global_ssim:.4f}, mark={base_mark_ssim:.4f}")
            print(f"  Vis: {vis_path}")
            print(f"  Output: {output_path}")
        except Exception as exc:
            print(f"Error processing {input_path}: {exc}")
            import traceback

            traceback.print_exc()

    print("\n[ok] GT mask inference complete.")


if __name__ == "__main__":
    main()
