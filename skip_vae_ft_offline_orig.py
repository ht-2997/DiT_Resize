import os
import time

import psutil
import torch
import torch.nn.functional as F
from accelerate import Accelerator
from lpips import LPIPS
from PIL import Image
from torch.utils.data import DataLoader, Dataset, Subset
from torchvision import transforms

try:
    from OptimalSkipVAE_orig import OptimalSkipVAE
except ImportError:
    from vae.OptimalSkipVAE_orig import OptimalSkipVAE


def dice_loss(pred, target, smooth=1e-5):
    pred_flat = pred.contiguous().view(-1)
    target_flat = target.contiguous().view(-1)
    intersection = (pred_flat * target_flat).sum()
    dice_coeff = (2.0 * intersection + smooth) / (pred_flat.sum() + target_flat.sum() + smooth)
    return 1.0 - dice_coeff


def print_memory_usage(stage="", device=None):
    if device is None:
        device = torch.cuda.current_device()
    allocated = torch.cuda.memory_allocated(device) / 1024**3
    reserved = torch.cuda.memory_reserved(device) / 1024**3
    process = psutil.Process(os.getpid())
    memory_gb = process.memory_info().rss / 1024**3
    print(
        f"[memory] {stage}: gpu_alloc={allocated:.2f}GB, "
        f"gpu_reserved={reserved:.2f}GB, ram={memory_gb:.2f}GB"
    )
    return allocated, reserved, memory_gb


class UltrasoundDataset(Dataset):
    def __init__(self, root_dir, pt_dir, size=256, use_dit_offline=True, dit_noise_std=0.02):
        self.clean_dir = os.path.join(root_dir, "clean")
        self.marked_dir = os.path.join(root_dir, "marked")
        self.pt_dir = pt_dir
        self.use_dit_offline = use_dit_offline
        self.dit_noise_std = dit_noise_std
        filenames = [f for f in os.listdir(self.clean_dir) if f.endswith(".png")]
        self.filenames = sorted(filenames)

        if self.use_dit_offline:
            available_pt = 0
            for name in self.filenames:
                pt_name = name.replace(".png", ".pt")
                pt_path = os.path.join(self.pt_dir, pt_name)
                if os.path.exists(pt_path):
                    available_pt += 1
            print(f"[Dataset] offline latent files: {available_pt}/{len(self.filenames)}")
            if available_pt == 0:
                print("[WARN] no offline latent files found, fallback to noise mode")
                self.use_dit_offline = False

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

        pt_name = name.replace(".png", ".pt")
        pt_path = os.path.join(self.pt_dir, pt_name)
        dummy_latent = torch.zeros(4, 64, 64)
        is_real_latent = torch.tensor(0)

        if self.use_dit_offline and os.path.exists(pt_path):
            try:
                dit_latent = torch.load(pt_path, map_location="cpu")
                while dit_latent.dim() > 3:
                    squeezed = False
                    for i in range(dit_latent.dim()):
                        if dit_latent.shape[i] == 1:
                            dit_latent = dit_latent.squeeze(i)
                            squeezed = True
                            break
                    if not squeezed:
                        break
                return self.transform(img_c), self.transform(img_m), dit_latent, torch.tensor(1)
            except Exception as e:
                print(f"[WARN] failed to load {pt_path}: {e}; fallback to noise")

        return self.transform(img_c), self.transform(img_m), dummy_latent, is_real_latent


def gaussian_window(size, sigma):
    coords = torch.arange(size).float()
    coords -= size // 2
    g = torch.exp(-(coords**2) / (2 * sigma**2))
    return g / g.sum()


def create_window(size, channel):
    _1d_window = gaussian_window(size, 1.5).unsqueeze(1)
    _2d_window = _1d_window.mm(_1d_window.t()).float().unsqueeze(0).unsqueeze(0)
    return _2d_window.expand(channel, 1, size, size).contiguous()


def calculate_ssim(img1, img2, window_size=11, mask=None):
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
        valid_pixels = mask_expanded.sum()
        if valid_pixels > 0:
            return (ssim_map * mask_expanded).sum() / valid_pixels
        return torch.tensor(1.0, device=img1.device)

    return ssim_map.mean()


def train():
    data_root = "/opt/public/wangzhiwei/Ultrasound_Mark_Data/DiT_dataset"
    pretrained_vae_path = "/home/huangtao/env/DiT_Resize/vae/4x_vae_ckpt"
    save_dir = "/home/huangtao/env/DiT_Resize/vae/ckpt_orig/"
    os.makedirs(save_dir, exist_ok=True)

    batch_size = 6
    num_workers = 4
    lr = 5e-5
    epochs = 150
    patience = 50
    val_size = 100

    use_dit_offline = True
    dit_noise_std = 0.08

    if use_dit_offline:
        save_dir = os.path.join(save_dir, "offline")
    else:
        save_dir = os.path.join(save_dir, "noise")
    os.makedirs(save_dir, exist_ok=True)

    dit_pt_dir = "/opt/public/wangzhiwei/Ultrasound_Mark_Data/DiT_dataset/pts"

    accelerator = Accelerator()

    print(f"loading base VAE and init skip model: {pretrained_vae_path}")
    skip_vae = OptimalSkipVAE(pretrained_vae_path=pretrained_vae_path, device=accelerator.device)

    init_ckpt = "/home/huangtao/env/DiT_Resize/vae/ckpt_orig/old/skip_vae_best.pt"
    if os.path.exists(init_ckpt):
        skip_vae.load_weights(init_ckpt)
    else:
        print(f"[WARN] init checkpoint not found, train from scratch: {init_ckpt}")

    lpips_fn = LPIPS(net="vgg").to(accelerator.device)
    lpips_fn.eval()
    for param in lpips_fn.parameters():
        param.requires_grad = False

    print(f"\n[Config] use_dit_offline={use_dit_offline}, dit_noise_std={dit_noise_std}")
    full_dataset = UltrasoundDataset(
        root_dir=data_root,
        pt_dir=dit_pt_dir,
        size=512,
        use_dit_offline=use_dit_offline,
        dit_noise_std=dit_noise_std,
    )
    indices = list(range(len(full_dataset)))
    train_dataset = Subset(full_dataset, indices[:-val_size])
    val_dataset = Subset(full_dataset, indices[-val_size:])

    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True, num_workers=num_workers)
    val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False, num_workers=num_workers)

    trainable_params = [
        {"params": list(skip_vae.skip_adapter.parameters())},
        {"params": list(skip_vae.feature_gate_1x.parameters())},
        {"params": list(skip_vae.fusion_block.parameters())},
        {"params": list(skip_vae.vae.decoder.conv_out.parameters())},
    ]

    total_trainable_params = sum(p.numel() for group in trainable_params for p in group["params"])
    print(f"strict trainable params: {total_trainable_params / 1e6:.2f}M")

    optimizer = torch.optim.AdamW(trainable_params, lr=lr, weight_decay=1e-4)

    skip_vae, optimizer, train_loader, val_loader = accelerator.prepare(
        skip_vae, optimizer, train_loader, val_loader
    )

    w_l1, w_lpips = 1.0, 0.2
    best_mask_ssim = -1.0
    epochs_no_improve = 0

    accelerator.print(f"Dataset: Train={len(train_dataset)}, Val={len(val_dataset)} | LR: {lr}")

    for epoch in range(epochs):
        epoch_start_time = time.time()
        skip_vae.train()

        for step, (x_c, x_m, z_dit, has_latent) in enumerate(train_loader):
            with accelerator.accumulate(skip_vae):
                x_c = x_c.to(accelerator.device)
                x_m = x_m.to(accelerator.device)

                if has_latent.all():
                    z_dit = z_dit.to(accelerator.device)
                else:
                    with torch.no_grad():
                        unwrapped_model = accelerator.unwrap_model(skip_vae)
                        z_clean = unwrapped_model.vae.encode(x_c).latent_dist.mode().detach()
                        noise = torch.randn_like(z_clean) * dit_noise_std
                        z_dit = z_clean + noise
                    if step == 0 and epoch == 0:
                        accelerator.print("[WARN] fallback to noise latent for missing offline DiT batch")

                diff = torch.abs(x_c - x_m)
                mark_region_mask = (diff.sum(dim=1, keepdim=True) > 0.05).float()

                out = skip_vae(x_m, z_dit)
                if not isinstance(out, tuple) or len(out) < 2:
                    raise RuntimeError("Expected tuple output (rec, pred_mask, ...) in training mode")
                rec_hybrid, pred_gate_mask = out[0], out[1]

                pixel_wise_l1 = F.l1_loss(rec_hybrid, x_c, reduction="none")
                penalty_weight = 1.0 + 4.0 * mark_region_mask
                loss_l1 = (pixel_wise_l1 * penalty_weight).mean()
                loss_lp = lpips_fn(rec_hybrid, x_c).mean()

                dilated_mark_mask = F.max_pool2d(mark_region_mask, kernel_size=3, stride=1, padding=1)
                target_gate_mask = 1.0 - dilated_mark_mask
                pred_gate_mask_resized = F.interpolate(
                    pred_gate_mask, size=target_gate_mask.shape[-2:], mode="bilinear"
                )
                loss_bce = F.binary_cross_entropy(pred_gate_mask_resized, target_gate_mask)
                pred_mark_mask = 1.0 - pred_gate_mask_resized
                loss_dice = dice_loss(pred_mark_mask, dilated_mark_mask)
                combined_mask_loss = loss_bce + loss_dice

                weighted_l1 = w_l1 * loss_l1
                weighted_lpips = w_lpips * loss_lp
                weighted_bce = 1.0 * combined_mask_loss
                total_loss = weighted_l1 + weighted_lpips + weighted_bce

                accelerator.backward(total_loss)
                optimizer.step()
                optimizer.zero_grad()

            if step % 50 == 0:
                accelerator.print(
                    f"Epoch {epoch} Step {step} | Loss: {total_loss.item():.4f} "
                    f"(L1: {weighted_l1.item():.4f}, LPIPS: {weighted_lpips.item():.4f}, BCE: {weighted_bce.item():.4f})"
                )

        skip_vae.eval()
        val_h_l1, val_h_ssim, val_h_mask_ssim = 0, 0, 0
        val_start_time = time.time()

        with torch.no_grad():
            for x_c, x_m, z_dit, has_latent in val_loader:
                unwrapped_model = accelerator.unwrap_model(skip_vae)
                x_c = x_c.to(accelerator.device)
                x_m = x_m.to(accelerator.device)

                if has_latent.all():
                    z_dit = z_dit.to(accelerator.device)
                else:
                    z_clean = unwrapped_model.vae.encode(x_c).latent_dist.mode().detach()
                    noise = torch.randn_like(z_clean) * dit_noise_std
                    z_dit = z_clean + noise

                diff = torch.abs(x_c - x_m)
                mark_region_mask = (diff.sum(dim=1, keepdim=True) > 0.1).float()
                rec_h = skip_vae(x_m, z_dit)

                val_h_l1 += F.l1_loss(rec_h, x_c).item()
                val_h_ssim += calculate_ssim(rec_h, x_c).item()
                val_h_mask_ssim += calculate_ssim(rec_h, x_c, mask=mark_region_mask).item()

        num_batches = len(val_loader)
        avg_h_l1, avg_h_ssim = val_h_l1 / num_batches, val_h_ssim / num_batches
        avg_h_mask_ssim = val_h_mask_ssim / num_batches

        accelerator.print(
            f"\n--- VAL Epoch {epoch} ---\n"
            f"  [Hybrid Skip Recon] : L1={avg_h_l1:.4f}, global_ssim={avg_h_ssim:.4f}, mark_ssim={avg_h_mask_ssim:.4f}\n"
            f"  Val Time: {time.time() - val_start_time:.2f}s\n"
        )

        print_memory_usage(f"Epoch {epoch} end")
        epoch_time = time.time() - epoch_start_time
        accelerator.print(f"  Epoch {epoch} Total Time: {epoch_time:.2f}s")

        if avg_h_mask_ssim > best_mask_ssim + 0.0001:
            best_mask_ssim = avg_h_mask_ssim
            epochs_no_improve = 0

            unwrapped_model = accelerator.unwrap_model(skip_vae)
            best_model_path = os.path.join(save_dir, "skip_vae_best.pt")

            if accelerator.is_main_process:
                unwrapped_model.save_weights(best_model_path)
            accelerator.print(f"new best mask ssim, saved to {best_model_path}")
        else:
            epochs_no_improve += 1
            accelerator.print(f"No improvement for {epochs_no_improve} epochs.")

        if epoch > 0 and epoch % 10 == 0 and accelerator.is_main_process:
            unwrapped_model = accelerator.unwrap_model(skip_vae)
            unwrapped_model.save_weights(os.path.join(save_dir, f"skip_vae_ep{epoch}.pt"))

        if epochs_no_improve >= patience:
            accelerator.print(f"Early stopping triggered! Best Mask SSIM: {best_mask_ssim:.4f}")
            break


if __name__ == "__main__":
    train()
