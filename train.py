import os
import random
import sys
import time
from dataclasses import dataclass
from typing import Callable

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from torch.utils.data import DataLoader, Dataset, Subset
from torchvision import transforms
from lpips import LPIPS

from vae.OptimalSkipVAE_orig import OptimalSkipVAE as OptimalSkipVAEOrig


class UltrasoundDataset(Dataset):
    def __init__(self, root_dir: str, size: int = 512):
        self.clean_dir = os.path.join(root_dir, "clean")
        self.marked_dir = os.path.join(root_dir, "marked")
        filenames = [f for f in os.listdir(self.clean_dir) if f.endswith(".png")]
        self.filenames = sorted(filenames)
        self.transform = transforms.Compose(
            [
                transforms.Resize((size, size), interpolation=transforms.InterpolationMode.BICUBIC),
                transforms.ToTensor(),
                transforms.Normalize([0.5, 0.5, 0.5], [0.5, 0.5, 0.5]),
            ]
        )

    def __len__(self):
        return len(self.filenames)

    def __getitem__(self, idx):
        name = self.filenames[idx]
        img_c = Image.open(os.path.join(self.clean_dir, name)).convert("RGB")
        img_m = Image.open(os.path.join(self.marked_dir, name)).convert("RGB")
        return self.transform(img_c), self.transform(img_m), name


@dataclass
class TrainConfig:
    data_root: str = "./example"
    pretrained_vae_path: str = "./vae/mri_vae"
    output_root: str = "./vis/bce_compare"
    save_root: str = "./vae/bce_compare"
    image_size: int = 512
    batch_size: int = 1
    num_workers: int = 0
    lr: float = 1e-4
    epochs: int = 50
    val_size: int = 1
    seed: int = 42
    dit_noise_std: float = 0.05
    mask_threshold: float = 0.1
    mask_dilate_kernel: int = 5
    coarse_dilate_kernel: int = 3
    w_l1: float = 1.0
    w_lpips: float = 0.2
    w_bce: float = 1.0
    w_coarse: float = 0.5
    lpips_precision: str = "auto"
    lpips_image_size: int | None = 256
    log_path: str = "./log.txt"
    vis_samples: int = 8
    log_interval: int = 10


def set_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def make_subsets(dataset: Dataset, val_size: int, seed: int):
    rng = np.random.default_rng(seed)
    indices = np.arange(len(dataset))
    rng.shuffle(indices)
    split = max(0, len(indices) - val_size)
    train_idx = indices[:split].tolist()
    val_idx = indices[split:].tolist()
    return Subset(dataset, train_idx), Subset(dataset, val_idx)


def make_loaders(train_subset: Subset, val_subset: Subset, batch_size: int, num_workers: int, seed: int):
    generator = torch.Generator().manual_seed(seed)
    train_loader = DataLoader(
        train_subset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        generator=generator,
    )
    val_loader = DataLoader(
        val_subset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
    )
    return train_loader, val_loader


def normalize_to_uint8(img_tensor: torch.Tensor) -> np.ndarray:
    # Input is [-1, 1], output HWC uint8.
    img = (img_tensor / 2 + 0.5).clamp(0, 1)
    img = img.permute(1, 2, 0).cpu().numpy()
    return (img * 255.0).astype(np.uint8)


def gray_to_uint8(mask_tensor: torch.Tensor) -> np.ndarray:
    # Input is [H, W] in [0,1], output uint8.
    mask = mask_tensor.clamp(0, 1).cpu().numpy()
    return (mask * 255.0).astype(np.uint8)


def dice_loss(pred: torch.Tensor, target: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    pred = pred.contiguous().view(pred.shape[0], -1)
    target = target.contiguous().view(target.shape[0], -1)
    intersection = (pred * target).sum(dim=1)
    denom = pred.sum(dim=1) + target.sum(dim=1)
    dice = (2.0 * intersection + eps) / (denom + eps)
    return 1.0 - dice.mean()

def maybe_resize_for_lpips(pred: torch.Tensor, target: torch.Tensor, lpips_size: int | None):
    if lpips_size is None:
        return pred, target
    if pred.shape[-2:] == (lpips_size, lpips_size):
        return pred, target
    pred = F.interpolate(pred, size=(lpips_size, lpips_size), mode="bilinear", align_corners=False)
    target = F.interpolate(target, size=(lpips_size, lpips_size), mode="bilinear", align_corners=False)
    return pred, target


def resolve_lpips_precision(precision: str, device: str) -> str:
    if precision == "auto":
        return "fp16" if device.startswith("cuda") else "fp32"
    return precision


def to_rgb(img: np.ndarray) -> np.ndarray:
    if img.ndim == 2:
        return np.stack([img, img, img], axis=-1)
    return img


class Tee:
    def __init__(self, *streams):
        self.streams = streams
        self.encoding = getattr(streams[0], "encoding", "utf-8")

    def write(self, data):
        for stream in self.streams:
            stream.write(data)

    def flush(self):
        for stream in self.streams:
            stream.flush()

    def isatty(self):
        return any(getattr(stream, "isatty", lambda: False)() for stream in self.streams)


def save_row_image(images: list[np.ndarray], out_path: str):
    if not images:
        return
    images = [to_rgb(img) for img in images]
    h, w, _ = images[0].shape
    canvas = np.zeros((h, w * len(images), 3), dtype=np.uint8)
    for idx, img in enumerate(images):
        canvas[:, idx * w : (idx + 1) * w] = img
    Image.fromarray(canvas).save(out_path)


def build_target_mask(x_clean: torch.Tensor, x_marked: torch.Tensor, threshold: float, dilate_kernel: int):
    diff = torch.abs(x_clean - x_marked)
    mark_region_mask = (diff.sum(dim=1, keepdim=True) > threshold).float()
    if dilate_kernel > 1:
        pad = dilate_kernel // 2
        mark_region_mask = F.max_pool2d(mark_region_mask, kernel_size=dilate_kernel, stride=1, padding=pad)
    target_gate_mask = 1.0 - mark_region_mask  # bg=1, mark=0
    return mark_region_mask, target_gate_mask


def train_one_model(
    model_name: str,
    model_ctor: Callable[[str, str], torch.nn.Module],
    cfg: TrainConfig,
    train_subset: Subset,
    val_subset: Subset,
    device: str,
):
    print(f"\n===== Train {model_name} =====")
    model = model_ctor(cfg.pretrained_vae_path, device=device)
    print(f"[{model_name}] no local skip weights loaded, training from scratch.")

    train_loader, val_loader = make_loaders(
        train_subset=train_subset,
        val_subset=val_subset,
        batch_size=cfg.batch_size,
        num_workers=cfg.num_workers,
        seed=cfg.seed,
    )

    gate_params = []
    if hasattr(model, "feature_gate_1x") and hasattr(model, "feature_gate_2x"):
        gate_params.append({"params": list(model.feature_gate_2x.parameters())})
        gate_params.append({"params": list(model.feature_gate_1x.parameters())})
    elif hasattr(model, "feature_gate"):
        gate_params.append({"params": list(model.feature_gate.parameters())})

    trainable_params = [
        {"params": list(model.skip_adapter.parameters())},
        *gate_params,
        {"params": list(model.fusion_block.parameters())},
        {"params": list(model.vae.decoder.conv_out.parameters())},
    ]
    optimizer = torch.optim.AdamW(trainable_params, lr=cfg.lr, weight_decay=1e-4)

    os.makedirs(cfg.save_root, exist_ok=True)
    model_save_dir = os.path.join(cfg.save_root, model_name)
    os.makedirs(model_save_dir, exist_ok=True)

    vae_dtype = model.vae_dtype
    best_val_bce = float("inf")
    best_path = os.path.join(model_save_dir, "skip_vae_best.pt")
    lpips_fn = LPIPS(net="vgg").to(device)
    lpips_fn.eval()
    for param in lpips_fn.parameters():
        param.requires_grad = False
    lpips_runtime_precision = resolve_lpips_precision(cfg.lpips_precision, device)
    if lpips_runtime_precision == "fp32":
        lpips_fn = lpips_fn.float()

    for epoch in range(cfg.epochs):
        model.train()
        running_train_total = 0.0
        running_train_l1 = 0.0
        running_train_lpips = 0.0
        running_train_bce = 0.0
        running_train_dice = 0.0
        running_train_coarse = 0.0
        num_train_batches = 0

        epoch_start_time = time.time()
        for step, (x_clean, x_marked, _) in enumerate(train_loader):
            x_clean = x_clean.to(device=device, dtype=vae_dtype)
            x_marked = x_marked.to(device=device, dtype=vae_dtype)

            with torch.no_grad():
                z_clean = model.vae.encode(x_clean).latent_dist.mode().detach()
                z_dit = z_clean + torch.randn_like(z_clean) * cfg.dit_noise_std

            diff = torch.abs(x_clean - x_marked)
            mark_region_mask = (diff.sum(dim=1, keepdim=True) > cfg.mask_threshold).float()
            if cfg.mask_dilate_kernel > 1:
                pad = cfg.mask_dilate_kernel // 2
                dilated_mark_mask = F.max_pool2d(
                    mark_region_mask, kernel_size=cfg.mask_dilate_kernel, stride=1, padding=pad
                )
            else:
                dilated_mark_mask = mark_region_mask
            target_gate_mask = 1.0 - dilated_mark_mask

            out = model(x_marked, z_dit)
            pred_gate_mask = None
            pred_gate_mask_2x = None
            rec_hybrid = None
            if isinstance(out, tuple):
                if len(out) == 3:
                    rec_hybrid, pred_gate_mask, pred_gate_mask_2x = out
                elif len(out) >= 2:
                    rec_hybrid, pred_gate_mask = out[:2]
            else:
                rec_hybrid = out

            if pred_gate_mask is None:
                raise RuntimeError("Model did not return attention mask in training mode.")
            pred_gate_mask = F.interpolate(
                pred_gate_mask, size=target_gate_mask.shape[-2:], mode="bilinear", align_corners=False
            )

            pixel_l1 = F.l1_loss(rec_hybrid, x_clean, reduction="none")
            penalty_weight = 1.0 + 4.0 * mark_region_mask
            loss_l1 = (pixel_l1 * penalty_weight).mean()

            rec_lpips, x_c_lpips = maybe_resize_for_lpips(rec_hybrid, x_clean, cfg.lpips_image_size)
            if lpips_runtime_precision == "fp32":
                with torch.autocast(device_type=device, enabled=False):
                    loss_lp = lpips_fn(rec_lpips.float(), x_c_lpips.float()).mean()
            else:
                loss_lp = lpips_fn(rec_lpips, x_c_lpips).mean()

            loss_bce = F.binary_cross_entropy(pred_gate_mask, target_gate_mask)
            pred_mark_mask = 1.0 - pred_gate_mask
            loss_dice = dice_loss(pred_mark_mask, dilated_mark_mask)
            combined_mask_loss = loss_bce + loss_dice

            loss_coarse = 0.0
            if pred_gate_mask_2x is not None:
                target_gate_mask_2x = F.interpolate(
                    target_gate_mask, size=pred_gate_mask_2x.shape[-2:], mode="nearest"
                )
                loss_coarse = F.binary_cross_entropy(pred_gate_mask_2x, target_gate_mask_2x)

            weighted_l1 = cfg.w_l1 * loss_l1
            weighted_lpips = cfg.w_lpips * loss_lp
            weighted_bce = cfg.w_bce * combined_mask_loss
            weighted_coarse = cfg.w_coarse * loss_coarse

            loss_total = weighted_l1 + weighted_lpips + weighted_bce + weighted_coarse

            optimizer.zero_grad(set_to_none=True)
            loss_total.backward()
            optimizer.step()

            running_train_total += loss_total.item()
            running_train_l1 += loss_l1.item()
            running_train_lpips += loss_lp.item()
            running_train_bce += loss_bce.item()
            running_train_dice += float(loss_dice)
            running_train_coarse += float(loss_coarse)
            num_train_batches += 1

            if step % cfg.log_interval == 0:
                print(
                    f"Epoch {epoch} Step {step} | Loss: {loss_total.item():.4f} "
                    f"(L1: {weighted_l1.item():.4f}, LPIPS: {weighted_lpips.item():.4f}, "
                    f"BCE: {weighted_bce.item():.4f}, Coarse: {weighted_coarse.item():.4f})\n"
                    f"  (BCE: {loss_bce.item():.4f}, Dice: {loss_dice.item():.4f})"
                )

        train_total = running_train_total / max(1, num_train_batches)
        train_l1 = running_train_l1 / max(1, num_train_batches)
        train_lpips = running_train_lpips / max(1, num_train_batches)
        train_bce = running_train_bce / max(1, num_train_batches)
        train_dice = running_train_dice / max(1, num_train_batches)
        train_coarse = running_train_coarse / max(1, num_train_batches)

        # Keep training mode in validation because current model APIs
        # only return attention mask in training mode.
        model.train()
        running_val_total = 0.0
        running_val_l1 = 0.0
        running_val_lpips = 0.0
        running_val_bce = 0.0
        running_val_dice = 0.0
        running_val_coarse = 0.0
        num_val_batches = 0
        val_start_time = time.time()
        with torch.no_grad():
            for x_clean, x_marked, _ in val_loader:
                x_clean = x_clean.to(device=device, dtype=vae_dtype)
                x_marked = x_marked.to(device=device, dtype=vae_dtype)
                z_clean = model.vae.encode(x_clean).latent_dist.mode()
                z_dit = z_clean + torch.randn_like(z_clean) * cfg.dit_noise_std

                diff = torch.abs(x_clean - x_marked)
                mark_region_mask = (diff.sum(dim=1, keepdim=True) > cfg.mask_threshold).float()
                if cfg.mask_dilate_kernel > 1:
                    pad = cfg.mask_dilate_kernel // 2
                    dilated_mark_mask = F.max_pool2d(
                        mark_region_mask, kernel_size=cfg.mask_dilate_kernel, stride=1, padding=pad
                    )
                else:
                    dilated_mark_mask = mark_region_mask
                target_gate_mask = 1.0 - dilated_mark_mask

                out = model(x_marked, z_dit)
                pred_gate_mask = None
                pred_gate_mask_2x = None
                rec_hybrid = None
                if isinstance(out, tuple):
                    if len(out) == 3:
                        rec_hybrid, pred_gate_mask, pred_gate_mask_2x = out
                    elif len(out) >= 2:
                        rec_hybrid, pred_gate_mask = out[:2]
                else:
                    rec_hybrid = out

                if pred_gate_mask is None:
                    raise RuntimeError("Model did not return attention mask in training mode.")
                pred_gate_mask = F.interpolate(
                    pred_gate_mask, size=target_gate_mask.shape[-2:], mode="bilinear", align_corners=False
                )

                pixel_l1 = F.l1_loss(rec_hybrid, x_clean, reduction="none")
                penalty_weight = 1.0 + 4.0 * mark_region_mask
                loss_l1 = (pixel_l1 * penalty_weight).mean()

                rec_lpips, x_c_lpips = maybe_resize_for_lpips(rec_hybrid, x_clean, cfg.lpips_image_size)
                if lpips_runtime_precision == "fp32":
                    with torch.autocast(device_type=device, enabled=False):
                        loss_lp = lpips_fn(rec_lpips.float(), x_c_lpips.float()).mean()
                else:
                    loss_lp = lpips_fn(rec_lpips, x_c_lpips).mean()

                val_bce = F.binary_cross_entropy(pred_gate_mask, target_gate_mask)
                pred_mark_mask = 1.0 - pred_gate_mask
                val_dice = dice_loss(pred_mark_mask, dilated_mark_mask)
                combined_mask_loss = val_bce + val_dice

                val_coarse = 0.0
                if pred_gate_mask_2x is not None:
                    target_gate_mask_2x = F.interpolate(
                        target_gate_mask, size=pred_gate_mask_2x.shape[-2:], mode="nearest"
                    )
                    val_coarse = F.binary_cross_entropy(pred_gate_mask_2x, target_gate_mask_2x)

                weighted_l1 = cfg.w_l1 * loss_l1
                weighted_lpips = cfg.w_lpips * loss_lp
                weighted_bce = cfg.w_bce * combined_mask_loss
                weighted_coarse = cfg.w_coarse * val_coarse
                val_total = weighted_l1 + weighted_lpips + weighted_bce + weighted_coarse

                running_val_total += val_total.item()
                running_val_l1 += loss_l1.item()
                running_val_lpips += loss_lp.item()
                running_val_bce += val_bce.item()
                running_val_dice += float(val_dice)
                running_val_coarse += float(val_coarse)
                num_val_batches += 1

        avg_val_total = running_val_total / max(1, num_val_batches)
        avg_val_l1 = running_val_l1 / max(1, num_val_batches)
        avg_val_lpips = running_val_lpips / max(1, num_val_batches)
        avg_val_bce = running_val_bce / max(1, num_val_batches)
        avg_val_dice = running_val_dice / max(1, num_val_batches)
        avg_val_coarse = running_val_coarse / max(1, num_val_batches)
        print(
            f"\n--- VAL Epoch {epoch} ---\n"
            f"  Total={avg_val_total:.4f}, L1={avg_val_l1:.4f}, LPIPS={avg_val_lpips:.4f}, "
            f"BCE={avg_val_bce:.4f}, Dice={avg_val_dice:.4f}, Coarse BCE={avg_val_coarse:.4f}\n"
            f"  Val Time: {time.time() - val_start_time:.2f}s"
        )
        print(f"  Epoch {epoch} Total Time: {time.time() - epoch_start_time:.2f}s")

        if avg_val_bce < best_val_bce:
            best_val_bce = avg_val_bce
            model.save_weights(best_path)

    final_path = os.path.join(model_save_dir, "skip_vae_final.pt")
    model.save_weights(final_path)
    print(f"[{model_name}] saved best={best_path}")
    print(f"[{model_name}] saved final={final_path}")
    return model, best_path


def visualize_attention_masks(
    model_name: str,
    model: torch.nn.Module,
    dataset_subset: Subset,
    cfg: TrainConfig,
    device: str,
):
    vis_dir = os.path.join(cfg.output_root, model_name)
    os.makedirs(vis_dir, exist_ok=True)

    model.train()  # returns (output, attention_mask, attention_mask_2x)
    vae_dtype = model.vae_dtype
    sample_count = min(cfg.vis_samples, len(dataset_subset))
    if sample_count == 0:
        print(f"[{model_name}] no samples available for visualization.")
        return

    print(f"[{model_name}] visualizing {sample_count} training samples to {vis_dir}")

    with torch.no_grad():
        for i in range(sample_count):
            x_clean, x_marked, name = dataset_subset[i]
            x_clean = x_clean.unsqueeze(0).to(device=device, dtype=vae_dtype)
            x_marked = x_marked.unsqueeze(0).to(device=device, dtype=vae_dtype)

            z_clean = model.vae.encode(x_clean).latent_dist.mode()
            z_dit = z_clean + torch.randn_like(z_clean) * cfg.dit_noise_std

            out = model(x_marked, z_dit)
            pred_output = None
            pred_bg_mask = None
            pred_bg_mask_2x = None
            if isinstance(out, tuple):
                if len(out) >= 1:
                    pred_output = out[0]
                if len(out) >= 2:
                    pred_bg_mask = out[1]
                if len(out) >= 3:
                    pred_bg_mask_2x = out[2]
            else:
                pred_output = out

            if pred_bg_mask is None:
                raise RuntimeError("Model did not return attention mask in training mode.")
            pred_bg_mask = F.interpolate(pred_bg_mask, size=x_marked.shape[-2:], mode="bilinear", align_corners=False)
            pred_mark_mask = 1.0 - pred_bg_mask  # bg=1, mark=0 -> mark=1
            if pred_bg_mask_2x is None:
                raise RuntimeError("Model did not return 2x attention mask for visualization.")
            pred_bg_mask_2x = F.interpolate(
                pred_bg_mask_2x, size=x_marked.shape[-2:], mode="bilinear", align_corners=False
            )
            pred_mark_mask_2x = 1.0 - pred_bg_mask_2x

            gt_mark_mask, _ = build_target_mask(
                x_clean=x_clean,
                x_marked=x_marked,
                threshold=cfg.mask_threshold,
                dilate_kernel=cfg.mask_dilate_kernel,
            )

            input_img = normalize_to_uint8(x_marked[0])
            gt_img = normalize_to_uint8(x_clean[0])
            pred_img = normalize_to_uint8(pred_output[0]) if pred_output is not None else input_img
            gt_mark = gray_to_uint8(gt_mark_mask[0, 0])
            pred_mark = gray_to_uint8(pred_mark_mask[0, 0])
            pred_mark_2x = gray_to_uint8(pred_mark_mask_2x[0, 0])

            stem = os.path.splitext(name)[0]
            recon_path = os.path.join(vis_dir, f"{i:03d}_{stem}_recon_compare.png")
            mask_path = os.path.join(vis_dir, f"{i:03d}_{stem}_mask_pyramid.png")
            save_row_image([input_img, pred_img, gt_img], recon_path)
            save_row_image([input_img, gt_mark, pred_mark, pred_mark_2x], mask_path)


def train():
    cfg = TrainConfig()
    set_seed(cfg.seed)

    os.makedirs(cfg.output_root, exist_ok=True)
    os.makedirs(cfg.save_root, exist_ok=True)

    log_path = os.path.abspath(cfg.log_path)
    log_dir = os.path.dirname(log_path)
    if log_dir:
        os.makedirs(log_dir, exist_ok=True)
    log_file = open(log_path, "w", encoding="utf-8")
    original_stdout = sys.stdout
    original_stderr = sys.stderr
    sys.stdout = Tee(sys.stdout, log_file)
    sys.stderr = Tee(sys.stderr, log_file)
    try:
        device = "cuda" if torch.cuda.is_available() else "cpu"
        print(f"Using device: {device}")
        print(f"Data root: {cfg.data_root}")
        print(f"Epochs per model: {cfg.epochs}")
        print("Objective: L1 + LPIPS + BCE/Dice + coarse BCE for pyramid mask training.")

        dataset = UltrasoundDataset(root_dir=cfg.data_root, size=cfg.image_size)
        train_subset, val_subset = make_subsets(dataset, val_size=cfg.val_size, seed=cfg.seed)
        print(f"Dataset split: train={len(train_subset)}, val={len(val_subset)}")

        model_defs = [
            ("_orig", lambda vae_path, device: OptimalSkipVAEOrig(vae_path, device=device)),
        ]

        trained_models = {}
        for model_name, model_ctor in model_defs:
            model, best_path = train_one_model(
                model_name=model_name,
                model_ctor=model_ctor,
                cfg=cfg,
                train_subset=train_subset,
                val_subset=val_subset,
                device=device,
            )
            trained_models[model_name] = (model, best_path)

        for model_name, (model, best_path) in trained_models.items():
            # Reload best checkpoint before visualization for consistent comparison.
            model.load_weights(best_path)
            visualize_attention_masks(
                model_name=model_name,
                model=model,
                dataset_subset=train_subset,
                cfg=cfg,
                device=device,
            )

        print("\nDone. Model trained and mask visualizations exported.")
        print(f"Weights root: {cfg.save_root}")
        print(f"Visualization root: {cfg.output_root}")
    finally:
        sys.stdout = original_stdout
        sys.stderr = original_stderr
        log_file.close()


if __name__ == "__main__":
    train()
