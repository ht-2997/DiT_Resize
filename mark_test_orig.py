import os
import sys
from glob import glob

import argparse
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from tqdm import tqdm
from torchvision import transforms

# Add local vae directory to import path
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "vae"))

from models import DiT_models
from diffusion import create_diffusion
from vae.OptimalSkipVAE_orig import OptimalSkipVAE


def preprocess_image(pil_img, target_size=512):
    """Resize and pad to square."""
    w, h = pil_img.size
    scale = target_size / max(w, h)
    new_w, new_h = int(w * scale), int(h * scale)
    resized_img = pil_img.resize((new_w, new_h), resample=Image.BICUBIC)

    new_img = Image.new("RGB", (target_size, target_size), (0, 0, 0))
    new_img.paste(resized_img, (0, 0))

    pixel_mask = np.zeros((target_size, target_size), dtype=np.float32)
    pixel_mask[:new_h, :new_w] = 1.0
    info = {"new_w": new_w, "new_h": new_h, "orig_w": w, "orig_h": h}
    return new_img, torch.from_numpy(pixel_mask), info


def postprocess_image(pil_img, info):
    """Crop valid area and resize back to original resolution."""
    valid_area = pil_img.crop((0, 0, info["new_w"], info["new_h"]))
    return valid_area.resize((info["orig_w"], info["orig_h"]), resample=Image.BICUBIC)


def postprocess_mask(mask_tensor, info):
    """Crop and resize mask to original resolution."""
    if mask_tensor.dim() == 4:
        mask_tensor = mask_tensor.squeeze(0).squeeze(0)
    elif mask_tensor.dim() == 3:
        mask_tensor = mask_tensor.squeeze(0)

    mask_np = mask_tensor.detach().float().cpu().numpy()
    valid_mask = mask_np[: info["new_h"], : info["new_w"]]

    mask_pil = Image.fromarray((valid_mask * 255).astype(np.uint8))
    mask_pil_resized = mask_pil.resize((info["orig_w"], info["orig_h"]), resample=Image.BICUBIC)
    return np.array(mask_pil_resized) / 255.0


def visualize_mark_comparison(input_img, output_img, gt_mask, pred_mask, dilated_mask, save_path):
    """Visualize input/output/GT/attention mask."""
    fig, axes = plt.subplots(2, 3, figsize=(20, 12))

    axes[0, 0].imshow(input_img)
    axes[0, 0].set_title("Input (With Mark)", fontsize=14)
    axes[0, 0].axis("off")

    axes[0, 1].imshow(output_img)
    axes[0, 1].set_title("Output (Mark Removed)", fontsize=14)
    axes[0, 1].axis("off")

    im1 = axes[0, 2].imshow(gt_mask, cmap="hot", vmin=0, vmax=1)
    axes[0, 2].set_title("GT Mark Mask (from clean-marked diff)", fontsize=14)
    axes[0, 2].axis("off")
    plt.colorbar(im1, ax=axes[0, 2], fraction=0.046, pad=0.04)

    im2 = axes[1, 0].imshow(pred_mask, cmap="hot", vmin=0, vmax=1)
    axes[1, 0].set_title("Predicted Attention Mask (bg=1, mark=0)", fontsize=14)
    axes[1, 0].axis("off")
    plt.colorbar(im2, ax=axes[1, 0], fraction=0.046, pad=0.04)

    im3 = axes[1, 1].imshow(dilated_mask, cmap="hot", vmin=0, vmax=1)
    axes[1, 1].set_title("Dilated GT Mask (kernel_size=3)", fontsize=14)
    axes[1, 1].axis("off")
    plt.colorbar(im3, ax=axes[1, 1], fraction=0.046, pad=0.04)

    diff_mask = gt_mask - dilated_mask
    im4 = axes[1, 2].imshow(diff_mask, cmap="RdBu", vmin=-1, vmax=1)
    axes[1, 2].set_title("Difference (GT - Dilated)", fontsize=14)
    axes[1, 2].axis("off")
    plt.colorbar(im4, ax=axes[1, 2], fraction=0.046, pad=0.04)

    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close()


def inference_single_image_with_mask(model, skip_vae, diffusion, input_img_path, clean_img_path, args, device):
    """Run one image and visualize the exact attention_mask returned by forward(train)."""
    input_img = Image.open(input_img_path).convert("RGB")
    padded_img, pixel_mask, info = preprocess_image(input_img, target_size=args.image_size)

    transform = transforms.Compose(
        [
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5]),
        ]
    )
    x = transform(padded_img).unsqueeze(0).to(device)
    pixel_mask = pixel_mask.unsqueeze(0).unsqueeze(0).to(device)

    gt_mask_tensor = None
    dilated_mask_tensor = None
    if clean_img_path and os.path.exists(clean_img_path):
        clean_img = Image.open(clean_img_path).convert("RGB")
        padded_clean, _, _ = preprocess_image(clean_img, target_size=args.image_size)
        x_clean = transform(padded_clean).unsqueeze(0).to(device)
        diff = torch.abs(x_clean - x)
        gt_mask_tensor = (diff.sum(dim=1, keepdim=True) > 0.1).float()
        dilated_mask_tensor = F.max_pool2d(gt_mask_tensor, kernel_size=3, stride=1, padding=1)
    else:
        print("  [Warning] Clean image not found, GT mask unavailable.")

    vae_dtype = next(skip_vae.vae.parameters()).dtype
    x_input = x.to(dtype=vae_dtype)
    pixel_mask = pixel_mask.to(dtype=vae_dtype)

    with torch.no_grad():
        skip_vae.eval()
        cond_latent = skip_vae.vae.encode(x_input).latent_dist.mode().mul_(args.mul_num)

        _, _, h_lat, w_lat = cond_latent.shape
        latent_mask = torch.nn.functional.interpolate(pixel_mask, size=(h_lat, w_lat), mode="nearest")
        patch_size = model.patch_size if hasattr(model, "patch_size") else 2
        h_token, w_token = h_lat // patch_size, w_lat // patch_size
        token_mask = torch.nn.functional.interpolate(latent_mask, size=(h_token, w_token), mode="nearest")
        dit_attn_mask = token_mask.flatten(2).squeeze(1)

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
            model_kwargs=dict(cond=cond_latent, mask=dit_attn_mask),
            progress=True,
            device=device,
        )
        samples = (samples / args.mul_num).to(dtype=vae_dtype)

    # Fast path requested: switch to train mode and read attention_mask directly from forward.
    skip_vae.train()
    with torch.enable_grad():
        output, attention_mask = skip_vae(x_input, samples)

    output = output.detach()
    attention_mask = attention_mask.detach()

    attention_mask_up = torch.nn.functional.interpolate(
        attention_mask,
        size=(args.image_size, args.image_size),
        mode="bilinear",
        align_corners=False,
    )

    output_processed = (output / 2 + 0.5).clamp(0, 1)
    output_processed = output_processed.cpu().permute(0, 2, 3, 1).numpy()[0]
    pred_pil_raw = Image.fromarray((output_processed * 255).astype(np.uint8))
    output_img = postprocess_image(pred_pil_raw, info)

    if gt_mask_tensor is not None:
        gt_mask = postprocess_mask(gt_mask_tensor, info)
    else:
        gt_mask = np.zeros((info["orig_h"], info["orig_w"]), dtype=np.float32)

    if dilated_mask_tensor is not None:
        dilated_mask_np = postprocess_mask(dilated_mask_tensor, info)
    else:
        dilated_mask_np = np.zeros((info["orig_h"], info["orig_w"]), dtype=np.float32)

    pred_mask_np = postprocess_mask(attention_mask_up, info)
    return input_img, output_img, gt_mask, pred_mask_np, dilated_mask_np


def main(args):
    torch.set_grad_enabled(False)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Using device: {device}")

    os.makedirs(args.output_dir, exist_ok=True)
    vis_dir = os.path.join(args.output_dir, "vis_1")
    os.makedirs(vis_dir, exist_ok=True)

    print("Loading models...")
    print(f"  Loading OptimalSkipVAE from {args.vae_path}...")
    skip_vae = OptimalSkipVAE(args.vae_path, device=device)

    if args.skip_weights and os.path.exists(args.skip_weights):
        print(f"  Loading skip weights from {args.skip_weights}...")
        skip_vae.load_weights(args.skip_weights)

    latent_size = args.image_size // args.vae_scale_factor
    model = DiT_models[args.model](input_size=latent_size, in_channels=8, learn_sigma=False).to(device)

    ckpt = torch.load(args.checkpoint, map_location=device, weights_only=False)
    state_dict = ckpt["ema"] if "ema" in ckpt else ckpt["model"]
    model.load_state_dict(state_dict)
    model.eval()

    diffusion = create_diffusion(str(args.num_sampling_steps), learn_sigma=False)

    if os.path.isdir(args.input):
        input_files = sorted(glob(os.path.join(args.input, "*.*")))
    else:
        input_files = [args.input]

    print(f"Found {len(input_files)} images to process")

    for input_path in tqdm(input_files):
        try:
            filename = os.path.basename(input_path)
            name, _ = os.path.splitext(filename)
            clean_path = os.path.join(args.clean_dir, filename) if args.clean_dir else None

            input_img, output_img, gt_mask, pred_mask, dilated_mask = inference_single_image_with_mask(
                model, skip_vae, diffusion, input_path, clean_path, args, device
            )

            vis_path = os.path.join(vis_dir, f"{name}_mark_comparison.png")
            visualize_mark_comparison(input_img, output_img, gt_mask, pred_mask, dilated_mask, vis_path)
            print(f"Processed: {filename}")

        except Exception as e:
            print(f"Error processing {input_path}: {e}")
            import traceback

            traceback.print_exc()
            continue

    print("\nMark visualization complete!")
    print(f"   - Visualizations saved to: {vis_dir}")
    print(f"   - Output images saved to: {args.output_dir}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="DiT Mark Removal with Mask Visualization")

    parser.add_argument(
        "--input",
        type=str,
        required=False,
        default="./example/marked",
        help="Input image path or directory containing marked images",
    )
    parser.add_argument(
        "--clean-dir",
        type=str,
        required=False,
        default="./example/clean",
        help="Directory containing clean ground truth images for GT mask calculation",
    )
    parser.add_argument("--output-dir", type=str, default="./vis/mark_pred_orig", help="Output directory for results")
    parser.add_argument(
        "--checkpoint", type=str, required=False, default="./DiT_ckpt/epoch_1000.pt", help="Path to DiT model checkpoint"
    )
    parser.add_argument("--vae-path", type=str, default="./vae/mri_vae", help="Path to base VAE model")
    parser.add_argument(
        "--skip-weights",
        type=str,
        default="./vae/orig/skip_vae_best.pt",
        help="Path to OptimalSkipVAE trained weights (optional)",
    )
    parser.add_argument("--model", type=str, default="DiT-S/2", help="DiT model architecture")
    parser.add_argument("--image-size", type=int, default=512, help="Input image size")
    parser.add_argument("--vae-scale-factor", type=int, default=4, help="VAE downsampling factor")
    parser.add_argument("--mul-num", type=float, default=1.551750, help="VAE latent scaling factor")
    parser.add_argument("--num-sampling-steps", type=int, default=10, help="Number of diffusion sampling steps")

    args = parser.parse_args()
    main(args)
