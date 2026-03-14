import torch
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader, Subset
from accelerate import Accelerator
from lpips import LPIPS
from torchvision import transforms
from PIL import Image
import os
import time
import gc
import psutil
from OptimalSkipVAE_1 import OptimalSkipVAE

def print_memory_usage(stage="", device=None):
    """打印当前显存和内存使用情况"""
    if device is None:
        device = torch.cuda.current_device()
    
    # GPU 显存
    allocated = torch.cuda.memory_allocated(device) / 1024**3  # GB
    reserved = torch.cuda.memory_reserved(device) / 1024**3   # GB
    
    # 系统内存
    process = psutil.Process(os.getpid())
    memory_gb = process.memory_info().rss / 1024**3  # GB
    
    print(f"[显存监控] {stage}: GPU显存已用={allocated:.2f}GB, 预留={reserved:.2f}GB, 系统内存={memory_gb:.2f}GB")
    return allocated, reserved, memory_gb


# ================= 1. 数据集定义 =================
class UltrasoundDataset(Dataset):
    def __init__(self, root_dir, size=256): 
        self.clean_dir = os.path.join(root_dir, "clean")
        self.marked_dir = os.path.join(root_dir, "marked")
        filenames = [f for f in os.listdir(self.clean_dir) if f.endswith('.png')]
        self.filenames = sorted(filenames)
        
        self.transform = transforms.Compose([
            transforms.Resize((size, size), interpolation=transforms.InterpolationMode.BICUBIC),
            transforms.ToTensor(),
            transforms.Normalize([0.5, 0.5, 0.5], [0.5, 0.5, 0.5]) 
        ])

    def __len__(self):
        return len(self.filenames)

    def __getitem__(self, idx):
        name = self.filenames[idx]
        img_c = Image.open(os.path.join(self.clean_dir, name)).convert("RGB")
        img_m = Image.open(os.path.join(self.marked_dir, name)).convert("RGB")
        return self.transform(img_c), self.transform(img_m)

# ================= 2. SSIM 计算 =================
def gaussian_window(size, sigma):
    coords = torch.arange(size).float()
    coords -= size // 2
    g = torch.exp(-(coords**2) / (2 * sigma**2))
    return g / g.sum()

def create_window(size, channel):
    _1D_window = gaussian_window(size, 1.5).unsqueeze(1)
    _2D_window = _1D_window.mm(_1D_window.t()).float().unsqueeze(0).unsqueeze(0)
    window = _2D_window.expand(channel, 1, size, size).contiguous()
    return window

def calculate_ssim(img1, img2, window_size=11, mask=None):
    img1 = (img1 / 2 + 0.5).clamp(0, 1)
    img2 = (img2 / 2 + 0.5).clamp(0, 1)
    channel = img1.size(1)
    window = create_window(window_size, channel).to(img1.device).type_as(img1)
    mu1 = F.conv2d(img1, window, padding=window_size//2, groups=channel)
    mu2 = F.conv2d(img2, window, padding=window_size//2, groups=channel)
    mu1_sq, mu2_sq, mu1_mu2 = mu1.pow(2), mu2.pow(2), mu1 * mu2
    sigma1_sq = F.conv2d(img1*img1, window, padding=window_size//2, groups=channel) - mu1_sq
    sigma2_sq = F.conv2d(img2*img2, window, padding=window_size//2, groups=channel) - mu2_sq
    sigma12 = F.conv2d(img1*img2, window, padding=window_size//2, groups=channel) - mu1_mu2
    C1, C2 = 0.01**2, 0.03**2
    ssim_map = ((2 * mu1_mu2 + C1) * (2 * sigma12 + C2)) / ((mu1_sq + mu2_sq + C1) * (sigma1_sq + sigma2_sq + C2))
    
    # 🌟 新增：如果传入了 mask，则只计算 mask 区域内的平均 SSIM
    if mask is not None:
        # mask 尺寸通常为 [B, 1, H, W]，需要扩展到与 ssim_map [B, C, H, W] 一致
        mask_expanded = mask.expand_as(ssim_map)
        valid_pixels = mask_expanded.sum()
        if valid_pixels > 0:
            return (ssim_map * mask_expanded).sum() / valid_pixels
        else:
            return torch.tensor(1.0, device=img1.device) # 如果没有 mask 区域，返回完美分数
            
    return ssim_map.mean()


# ================= 3. 训练主函数 =================
def train():
    # --- 配置区域 ---
    data_root = "./example"
    pretrained_vae_path = "./vae/mri_vae"
    save_dir = "./vae/orig" 
    os.makedirs(save_dir, exist_ok=True)
    
    batch_size = 1
    num_workers = 16
    lr = 1e-4
    epochs = 150
    patience = 50
    val_size = 1
    
    # 去除混合精度设置，回归纯净的 FP32
    accelerator = Accelerator()
    
    # 加载封装的 Skip VAE
    print(f"正在加载基础 VAE 并初始化 Skip 架构: {pretrained_vae_path}")
    skip_vae = OptimalSkipVAE(pretrained_vae_path=pretrained_vae_path, device=accelerator.device)
    skip_vae.load_weights('./vae/mri_vae/skip_vae_best.pt')
    # 准备 LPIPS 损失函数
    lpips_fn = LPIPS(net='vgg').to(accelerator.device)
    lpips_fn.eval() 
    for param in lpips_fn.parameters(): param.requires_grad = False
    
    full_dataset = UltrasoundDataset(root_dir=data_root, size=512)
    indices = list(range(len(full_dataset)))
    train_dataset = Subset(full_dataset, indices[:-val_size])
    val_dataset = Subset(full_dataset, indices[-val_size:])
    
    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True, num_workers=num_workers)
    val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False, num_workers=num_workers)
    
    # 统计并锁定可训练参数
    trainable_params = [
        {'params': list(skip_vae.skip_adapter.parameters())},
        {'params': list(skip_vae.feature_gate.parameters())},
        {'params': list(skip_vae.fusion_block.parameters())},
        {'params': list(skip_vae.vae.decoder.conv_out.parameters())}
    ]
    
    total_trainable_params = sum(p.numel() for group in trainable_params for p in group['params'])
    print(f"严格锁定的可训练参数量: {total_trainable_params / 1e6:.2f}M")

    # 优化器
    optimizer = torch.optim.AdamW(
        trainable_params, 
        lr=lr,
        weight_decay=1e-4
    )
    
    # 使用 accelerator 包装
    skip_vae, optimizer, train_loader, val_loader = accelerator.prepare(skip_vae, optimizer, train_loader, val_loader)
    
    w_l1, w_lpips = 1.0, 0.2 
    
    best_mask_ssim = -1.0
    epochs_no_improve = 0

    accelerator.print(f"Dataset: Train={len(train_dataset)}, Val={len(val_dataset)} | LR: {lr}")
    
    for epoch in range(epochs):
        epoch_start_time = time.time()
        skip_vae.train()
        
        for step, (x_c, x_m, z_dit) in enumerate(train_loader):
            with accelerator.accumulate(skip_vae):
                
                x_c = x_c.to(accelerator.device)
                x_m = x_m.to(accelerator.device)
                z_dit = z_dit.to(accelerator.device)  # 使用离线 DiT 去噪后的 latent
                
                diff = torch.abs(x_c - x_m)
                mark_region_mask = (diff.sum(dim=1, keepdim=True) > 0.05).float()
                # 使用 MaxPool 将 Mask 的高亮区域向外扩张，kernel_size 越大扩张越狠
                # 建议先用 kernel_size=5 (向外扩张 2 个像素) 试试
                mark_region_mask = F.max_pool2d(mark_region_mask, kernel_size=5, stride=1, padding=2)
                target_gate_mask = 1.0 - mark_region_mask

                rec_hybrid, pred_gate_mask = skip_vae(x_m, z_dit)
                
                pixel_wise_l1 = F.l1_loss(rec_hybrid, x_c, reduction='none')
                penalty_weight = 1.0 + 4.0 * mark_region_mask 
                loss_l1 = (pixel_wise_l1 * penalty_weight).mean()
                # loss_lp = lpips_fn(rec_hybrid, x_c).mean()
                loss_lp = torch.tensor(0.0, device=accelerator.device)

                pred_gate_mask_resized = F.interpolate(pred_gate_mask, size=target_gate_mask.shape[-2:], mode='bilinear')
                loss_bce = F.binary_cross_entropy(pred_gate_mask_resized, target_gate_mask)
                weighted_l1 = w_l1 * loss_l1
                weighted_lpips = w_lpips * loss_lp
                weighted_bce = 1.0 * loss_bce
                
                total_loss = weighted_l1 + weighted_lpips + weighted_bce
                
                accelerator.backward(total_loss)
                optimizer.step()
                optimizer.zero_grad()
                
            if step % 50 == 0:
                accelerator.print(
                    f"Epoch {epoch} Step {step} | Loss: {total_loss.item():.4f} "
                    f"(L1: {weighted_l1.item():.4f}, LPIPS: {weighted_lpips.item():.4f}, BCE: {weighted_bce.item():.4f})"
                )

        # --- 验证阶段 ---
        skip_vae.eval()
        val_h_l1, val_h_ssim, val_h_mask_ssim = 0, 0, 0
        val_start_time = time.time()
        
        with torch.no_grad():
            for x_c, x_m, z_dit in val_loader:
                unwrapped_model = accelerator.unwrap_model(skip_vae)
                
                x_c = x_c.to(accelerator.device)
                x_m = x_m.to(accelerator.device)
                z_dit = z_dit.to(accelerator.device)  # 使用离线 DiT 去噪后的 latent
                
                diff = torch.abs(x_c - x_m)
                mark_region_mask = (diff.sum(dim=1, keepdim=True) > 0.1).float()
                rec_h = skip_vae(x_m, z_dit)
                
                val_h_l1 += F.l1_loss(rec_h, x_c).item()
                val_h_ssim += calculate_ssim(rec_h, x_c).item()
                val_h_mask_ssim += calculate_ssim(rec_h, x_c, mask=mark_region_mask).item()
        
        num_batches = len(val_loader)
        avg_h_l1, avg_h_ssim = val_h_l1/num_batches, val_h_ssim/num_batches
        avg_h_mask_ssim = val_h_mask_ssim / num_batches
        
        accelerator.print(
            f"\n--- VAL Epoch {epoch} ---\n"
            f"  [Hybrid Skip Recon] : L1={avg_h_l1:.4f}, 全图SSIM={avg_h_ssim:.4f}, Mark区域SSIM={avg_h_mask_ssim:.4f}\n" # 🌟 打印局部 SSIM
            f"  Val Time: {time.time() - val_start_time:.2f}s\n"
        )
        
        # 打印显存
        print_memory_usage(f"Epoch {epoch} 结束")
        
        # 打印 Epoch 用时
        epoch_time = time.time() - epoch_start_time
        accelerator.print(f"  Epoch {epoch} Total Time: {epoch_time:.2f}s")
        
        # --- 早停与保存逻辑 (基于 Mark 区域 SSIM) ---
        if avg_h_mask_ssim > best_mask_ssim + 0.0001:
            best_mask_ssim = avg_h_mask_ssim
            epochs_no_improve = 0
            
            unwrapped_model = accelerator.unwrap_model(skip_vae)
            best_model_path = os.path.join(save_dir, "skip_vae_best.pt")
            
            if accelerator.is_main_process:
                unwrapped_model.save_weights(best_model_path)
            accelerator.print(f"🎉 New Best Mask SSIM! Weights saved to {best_model_path}")
            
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