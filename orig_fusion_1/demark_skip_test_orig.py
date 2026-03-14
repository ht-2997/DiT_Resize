import torch
import torch.nn.functional as F
import numpy as np
import argparse
import os
import sys
from glob import glob
from PIL import Image
from tqdm import tqdm
import matplotlib.pyplot as plt

# 添加 vae 目录到路径
sys.path.insert(0, os.path.join(os.path.dirname(__file__), 'vae'))

from models import DiT_models
from diffusion import create_diffusion
from torchvision import transforms
from vae.OptimalSkipVAE_orig import OptimalSkipVAE


def gaussian_window(window_size, sigma):
    """创建高斯窗口"""
    gauss = torch.Tensor([np.exp(-(x - window_size//2)**2/float(2*sigma**2)) for x in range(window_size)])
    return gauss / gauss.sum()


def create_window(window_size, channel):
    """创建用于SSIM计算的窗口"""
    _1D_window = gaussian_window(window_size, 1.5).unsqueeze(1)
    _2D_window = _1D_window.mm(_1D_window.t()).float().unsqueeze(0).unsqueeze(0)
    window = _2D_window.expand(channel, 1, window_size, window_size).contiguous()
    return window


def calculate_ssim(img1, img2, window_size=11, mask=None):
    """
    计算两张图像的全局或带掩码的局部 SSIM
    """
    if img1.dim() == 3:
        img1 = img1.unsqueeze(0)
    if img2.dim() == 3:
        img2 = img2.unsqueeze(0)
        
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
        mask_expanded = mask.expand_as(ssim_map)
        valid_pixels = mask_expanded.sum()
        if valid_pixels > 0:
            return ((ssim_map * mask_expanded).sum() / valid_pixels).item()
        else:
            return 1.0 # 如果没有 mask 区域，返回完美分数
            
    return ssim_map.mean().item()


def preprocess_image(pil_img, target_size=1024):
    """图像预处理：调整大小到 1024 并添加padding"""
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
    """图像后处理：裁剪到原始尺寸"""
    valid_area = pil_img.crop((0, 0, info['new_w'], info['new_h']))
    final_img = valid_area.resize((info['orig_w'], info['orig_h']), resample=Image.BICUBIC)
    return final_img


def visualize_comparison(input_img, output_img, save_path, global_ssim=None, mark_ssim=None):
    """可视化对比：输入图像和输出图像并排显示，包含两种SSIM"""
    fig, axes = plt.subplots(1, 2, figsize=(12, 6))
    
    axes[0].imshow(input_img)
    axes[0].set_title('Input (With Mark)', fontsize=14)
    axes[0].axis('off')
    
    axes[1].imshow(output_img)
    
    # 动态构建带有双 SSIM 评价的标题
    title = 'Output (Mark Removed)'
    if global_ssim is not None and mark_ssim is not None:
        title += f'\nGlobal SSIM: {global_ssim:.4f} | Mark SSIM: {mark_ssim:.4f}'
    
    axes[1].set_title(title, fontsize=14)
    axes[1].axis('off')
    
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.close()


def inference_single_image(model, skip_vae, diffusion, input_img_path, clean_img_path, args, device, calculate_ssim_flag=False):
    """对单张图像进行推理，返回输入图、输出图、SSIM以及DiT的输出Tensor"""
    # 1. 加载并处理 Mark 图像
    input_img = Image.open(input_img_path).convert("RGB")
    padded_img, pixel_mask, info = preprocess_image(input_img, target_size=args.image_size)
    
    transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5])
    ])
    x_1024 = transform(padded_img).unsqueeze(0).to(device)
    pixel_mask = pixel_mask.unsqueeze(0).unsqueeze(0).to(device)
    
    # 2. 尝试加载 Clean 图像 (用于计算 SSIM 和 Mask)
    x_clean = None
    mask = None
    if calculate_ssim_flag and clean_img_path and os.path.exists(clean_img_path):
        clean_img = Image.open(clean_img_path).convert("RGB")
        padded_clean, _, _ = preprocess_image(clean_img, target_size=args.image_size)
        x_clean = transform(padded_clean).unsqueeze(0).to(device)
        
        diff = torch.abs(x_clean - x_1024)
        mask = (diff.sum(dim=1, keepdim=True) > 0.1).float()
    
    if hasattr(skip_vae.vae, 'dtype'):
        target_dtype = skip_vae.vae.dtype
        x_1024 = x_1024.to(target_dtype)
        pixel_mask = pixel_mask.to(target_dtype)
        if x_clean is not None:
            x_clean = x_clean.to(target_dtype)
    
    with torch.no_grad():
        skip_vae.eval()
        # 下采样到 512 用于 VAE encode
        x_512 = F.interpolate(x_1024, size=(512, 512), mode='bilinear', align_corners=False)
        cond_latent = skip_vae.vae.encode(x_512).latent_dist.mode().mul_(args.mul_num)
        
        B, C, H_lat, W_lat = cond_latent.shape
        latent_mask = torch.nn.functional.interpolate(pixel_mask, size=(H_lat, W_lat), mode='nearest')
        patch_size = model.patch_size if hasattr(model, "patch_size") else 2
        H_token, W_token = H_lat // patch_size, W_lat // patch_size
        token_mask = torch.nn.functional.interpolate(latent_mask, size=(H_token, W_token), mode='nearest')
        attention_mask = token_mask.flatten(2).squeeze(1)
        
        z = torch.randn_like(cond_latent)
        
        def model_fn(x_t, t, **kwargs):
            out = model(x_t, t, condition=kwargs['cond'], attention_mask=kwargs['mask'])
            if out.shape[1] == 8:
                out, _ = torch.split(out, 4, dim=1)
            return out
        
        samples = diffusion.p_sample_loop(
            model_fn, z.shape, z, clip_denoised=False,
            model_kwargs=dict(cond=cond_latent, mask=attention_mask),
            progress=True, device=device
        )
        
        samples = samples / args.mul_num
        
        # 保存DiT输出的tensor
        dit_latent_tensor = samples.clone().detach().cpu()
        
        # 调用OptimalSkipVAE的 forward_2x 进行 1024 分辨率融合解码
        samples = skip_vae.forward_2x(x_1024, samples)
        
        # 🌟 计算双重 SSIM (Global & Mark) - 在 1024 分辨率上计算
        global_ssim, mark_ssim = None, None
        if x_clean is not None:
            global_ssim = calculate_ssim(x_clean, samples)
            mark_ssim = calculate_ssim(x_clean, samples, mask=mask)
        elif calculate_ssim_flag:
            print(f"  [警告] 找不到对应的干净图片，跳过 SSIM 计算。")
        
        # 图像后处理
        samples = (samples / 2 + 0.5).clamp(0, 1)
        samples = samples.cpu().permute(0, 2, 3, 1).numpy()[0]
        pred_pil_raw = Image.fromarray((samples * 255).astype(np.uint8))
        output_img = postprocess_image(pred_pil_raw, info)
    
    return input_img, output_img, global_ssim, mark_ssim, dit_latent_tensor


def main(args):
    torch.set_grad_enabled(False)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Using device: {device}")
    
    os.makedirs(args.output_dir, exist_ok=True)
    vis_dir = os.path.join(args.output_dir, "vis")
    os.makedirs(vis_dir, exist_ok=True)
    
    print(f"Loading models...")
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
    
    for i, input_path in enumerate(tqdm(input_files)):
        try:
            filename = os.path.basename(input_path)
            name, ext = os.path.splitext(filename)
            
            # 🌟 自动寻找同名的 clean 图片
            clean_path = os.path.join(args.clean_dir, filename) if args.clean_dir else None
            
            input_img, output_img, global_ssim, mark_ssim, dit_latent_tensor = inference_single_image(
                model, skip_vae, diffusion, input_path, clean_path, args, device, 
                calculate_ssim_flag=args.calculate_ssim
            )
            
            # 保存可视化（现在包含两个 SSIM 值）
            vis_path = os.path.join(vis_dir, f"{name}_comparison.png")
            visualize_comparison(input_img, output_img, vis_path, global_ssim, mark_ssim)
            
            # 保存 Tensor
            # tensor_output_path = os.path.join(args.output_dir, f"{name}.pt")
            # torch.save(dit_latent_tensor, tensor_output_path)
            
            # 保存原图尺寸的清理输出
            output_path = os.path.join(args.output_dir, f"{name}_cleaned{ext}")
            output_img.save(output_path)
            
            print(f"Processed: {filename}")
            if global_ssim is not None:
                print(f"  - Global SSIM: {global_ssim:.4f}, Mark SSIM: {mark_ssim:.4f}")
            
        except Exception as e:
            print(f"Error processing {input_path}: {e}")
            import traceback
            traceback.print_exc()
            continue
    
    print(f"\n✅ Inference complete!")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="DiT Mark Removal with OptimalSkipVAE")
    
    parser.add_argument("--input", type=str, required=False, default='./example/marked', 
                        help="Input image path or directory containing marked images")
    # 🌟 新增 clean 目录参数，用于求差和计算 SSIM
    parser.add_argument("--clean-dir", type=str, required=False, default='./example/clean', 
                        help="Directory containing clean ground truth images for SSIM calculation")
    parser.add_argument("--output-dir", type=str, default="./vis/inference_results_orig",
                        help="Output directory for cleaned images")
    parser.add_argument("--checkpoint", type=str, required=False, default="./DiT_ckpt/epoch_1000.pt",
                        help="Path to DiT model checkpoint")
    parser.add_argument("--vae-path", type=str, default="./vae/mri_vae",
                        help="Path to base VAE model")
    parser.add_argument("--skip-weights", type=str, default="./vae/orig_local/skip_vae_best.pt",
                        help="Path to OptimalSkipVAE trained weights (optional)")
    parser.add_argument("--model", type=str, default="DiT-S/2",
                        help="DiT model architecture")
    parser.add_argument("--image-size", type=int, default=1024,
                        help="Input image size (now default 1024)")
    parser.add_argument("--vae-scale-factor", type=int, default=4,
                        help="VAE downsampling factor")
    parser.add_argument("--mul-num", type=float, default=1.551750,
                        help="VAE latent scaling factor")
    parser.add_argument("--num-sampling-steps", type=int, default=10,
                        help="Number of diffusion sampling steps")
    parser.add_argument("--calculate-ssim", action="store_true", default=True,
                        help="Calculate and display SSIM score in visualization")
    
    args = parser.parse_args()
    main(args)