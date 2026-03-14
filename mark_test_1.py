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
from vae.OptimalSkipVAE_1 import OptimalSkipVAE


def preprocess_image(pil_img, target_size=512):
    """图像预处理：调整大小并添加padding"""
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


def postprocess_mask(mask_tensor, info):
    """后处理 mask：裁剪到原始尺寸"""
    # mask_tensor: (1, 1, H, W) or (H, W)
    if mask_tensor.dim() == 4:
        mask_tensor = mask_tensor.squeeze(0).squeeze(0)
    elif mask_tensor.dim() == 3:
        mask_tensor = mask_tensor.squeeze(0)
    
    mask_np = mask_tensor.cpu().numpy()
    h, w = mask_np.shape
    
    # 裁剪到有效区域
    valid_mask = mask_np[:info['new_h'], :info['new_w']]
    
    # resize 到原始尺寸
    from PIL import Image
    mask_pil = Image.fromarray((valid_mask * 255).astype(np.uint8))
    mask_pil_resized = mask_pil.resize((info['orig_w'], info['orig_h']), resample=Image.BICUBIC)
    mask_resized = np.array(mask_pil_resized) / 255.0
    
    return mask_resized


def visualize_mark_comparison(input_img, output_img, gt_mask, pred_mask, dilated_mask, save_path):
    """可视化对比：输入图像、输出图像、GT mask、预测 mask、扩张 mask、差异图"""
    fig, axes = plt.subplots(2, 3, figsize=(20, 12))
    
    # 输入图像（带标记）
    axes[0, 0].imshow(input_img)
    axes[0, 0].set_title('Input (With Mark)', fontsize=14)
    axes[0, 0].axis('off')
    
    # 输出图像（去除标记）
    axes[0, 1].imshow(output_img)
    axes[0, 1].set_title('Output (Mark Removed)', fontsize=14)
    axes[0, 1].axis('off')
    
    # GT Mask (通过 clean 和 marked 图像计算得到)
    im1 = axes[0, 2].imshow(gt_mask, cmap='hot', vmin=0, vmax=1)
    axes[0, 2].set_title('GT Mark Mask (from clean-marked diff)', fontsize=14)
    axes[0, 2].axis('off')
    plt.colorbar(im1, ax=axes[0, 2], fraction=0.046, pad=0.04)
    
    # 预测的 Mask (来自 feature_gate)
    im2 = axes[1, 0].imshow(pred_mask, cmap='hot', vmin=0, vmax=1)
    axes[1, 0].set_title('Predicted Mark Mask (feature_gate output)', fontsize=14)
    axes[1, 0].axis('off')
    plt.colorbar(im2, ax=axes[1, 0], fraction=0.046, pad=0.04)
    
    # 扩张后的 Mask (kernel_size=5)
    im3 = axes[1, 1].imshow(dilated_mask, cmap='hot', vmin=0, vmax=1)
    axes[1, 1].set_title('Dilated GT Mask (kernel_size=5)', fontsize=14)
    axes[1, 1].axis('off')
    plt.colorbar(im3, ax=axes[1, 1], fraction=0.046, pad=0.04)
    
    # GT vs 扩张的差异图
    diff_mask = gt_mask - dilated_mask
    im4 = axes[1, 2].imshow(diff_mask, cmap='RdBu', vmin=-1, vmax=1)
    axes[1, 2].set_title('Difference (GT - Dilated)', fontsize=14)
    axes[1, 2].axis('off')
    plt.colorbar(im4, ax=axes[1, 2], fraction=0.046, pad=0.04)
    
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.close()


def inference_single_image_with_mask(model, skip_vae, diffusion, input_img_path, clean_img_path, args, device):
    """对单张图像进行推理，返回输入图、输出图、GT mask、预测 mask"""
    # 1. 加载并处理 Mark 图像
    input_img = Image.open(input_img_path).convert("RGB")
    padded_img, pixel_mask, info = preprocess_image(input_img, target_size=args.image_size)
    
    transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5])
    ])
    x = transform(padded_img).unsqueeze(0).to(device)
    pixel_mask = pixel_mask.unsqueeze(0).unsqueeze(0).to(device)
    
    # 2. 加载 Clean 图像并计算 GT Mask
    gt_mask = None
    if clean_img_path and os.path.exists(clean_img_path):
        clean_img = Image.open(clean_img_path).convert("RGB")
        padded_clean, _, _ = preprocess_image(clean_img, target_size=args.image_size)
        x_clean = transform(padded_clean).unsqueeze(0).to(device)
        
        # 动态计算出真正的 Mark 区域 Mask (1 表示 mark, 0 表示背景)
        diff = torch.abs(x_clean - x)
        gt_mask_tensor = (diff.sum(dim=1, keepdim=True) > 0.1).float()
        
        # 计算扩张后的 Mask（与训练时一致）
        dilated_mask_tensor = gt_mask_tensor.clone()
        dilated_mask_tensor = F.max_pool2d(dilated_mask_tensor, kernel_size=3, stride=1, padding=1)
    else:
        print(f"  [警告] 找不到对应的干净图片，无法计算 GT Mask。")
        gt_mask_tensor = None
    
    if hasattr(skip_vae.vae, 'dtype'):
        target_dtype = skip_vae.vae.dtype
        x = x.to(target_dtype)
        pixel_mask = pixel_mask.to(target_dtype)
    
    with torch.no_grad():
        skip_vae.eval()
        cond_latent = skip_vae.vae.encode(x).latent_dist.mode().mul_(args.mul_num)
        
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
        
        # ========== 修改 forward 以获取 attention_mask ==========
        # 手动执行 forward 的前半部分以获取 attention_mask
        if x.dtype != skip_vae.vae_dtype:
            x = x.to(dtype=skip_vae.vae_dtype)
        if samples.dtype != skip_vae.vae_dtype:
            samples = samples.to(dtype=skip_vae.vae_dtype)
        
        # 获取 skip features（与 OptimalSkipVAE_1.py forward 完全一致）
        with torch.no_grad():
            # Encoder 1x 特征
            x = skip_vae.vae.encoder.conv_in(x)
            skip_1x = x
            for resnet in skip_vae.vae.encoder.down_blocks[0].resnets:
                skip_1x = resnet(skip_1x, temb=None)
            
            # Encoder 2x 特征（注意：down_blocks[0] 的输入是 conv_in 的输出，不是 resnet 后的）
            x = skip_vae.vae.encoder.down_blocks[0](x)
            skip_2x = x
            for resnet in skip_vae.vae.encoder.down_blocks[1].resnets:
                skip_2x = resnet(skip_2x, temb=None)
            
            # Decoder 特征
            decoder = skip_vae.vae.decoder
            x_dec = skip_vae.vae.post_quant_conv(samples)
            x_dec = decoder.conv_in(x_dec)
            x_dec = decoder.mid_block(x_dec, temb=None)
            
            # Decoder 2x 特征
            dec_2x = None
            target_up_idx = len(decoder.up_blocks) - 2
            for i, block in enumerate(decoder.up_blocks):
                if i == target_up_idx:
                    temp_x = x_dec
                    for resnet in block.resnets:
                        temp_x = resnet(temp_x, temb=None)
                    dec_2x = temp_x
                    x_dec = temp_x
                    if block.upsamplers is not None:
                        for upsampler in block.upsamplers:
                            x_dec = upsampler(x_dec)
                else:
                    x_dec = block(x_dec)
            x_decoder = decoder.conv_norm_out(x_dec)
            x_decoder = decoder.conv_act(x_decoder)
        
        # 计算 attention_mask（4 个特征融合）
        skip_features = skip_vae.skip_adapter(skip_1x)
        if skip_features.shape[-2:] != x_decoder.shape[-2:]:
            skip_features = F.interpolate(skip_features, size=x_decoder.shape[-2:], mode='bilinear', align_corners=False)
        
        skip_2x_up = F.interpolate(skip_2x, size=x_decoder.shape[-2:], mode='bilinear', align_corners=False)
        dec_2x_up = F.interpolate(dec_2x, size=x_decoder.shape[-2:], mode='bilinear', align_corners=False)
        
        gate_input = torch.cat([skip_features, x_decoder, skip_2x_up, dec_2x_up], dim=1)
        pred_mask_latent = skip_vae.feature_gate(gate_input)  # (B, 1, H, W), 值域 [0, 1]
        
        # 上采样到原始图像尺寸
        pred_mask = torch.nn.functional.interpolate(
            pred_mask_latent, 
            size=(args.image_size, args.image_size), 
            mode='bilinear', 
            align_corners=False
        )
        
        # 融合并解码（添加残差连接，与 OptimalSkipVAE_1.py 一致）
        gated_skip_features = skip_features * pred_mask_latent
        fused_input = torch.cat([x_decoder, gated_skip_features], dim=1)
        fused_residual = skip_vae.fusion_block(fused_input)
        fused_features = x_decoder + fused_residual  # 残差连接
        output = skip_vae.vae.decoder.conv_out(fused_features)
        
        # 图像后处理
        output_processed = (output / 2 + 0.5).clamp(0, 1)
        output_processed = output_processed.cpu().permute(0, 2, 3, 1).numpy()[0]
        pred_pil_raw = Image.fromarray((output_processed * 255).astype(np.uint8))
        output_img = postprocess_image(pred_pil_raw, info)
        
        # GT Mask 后处理
        if gt_mask_tensor is not None:
            gt_mask = postprocess_mask(gt_mask_tensor, info)
        else:
            gt_mask = np.zeros((info['orig_h'], info['orig_w']))
        
        # 扩张 Mask 后处理
        if dilated_mask_tensor is not None:
            dilated_mask_np = postprocess_mask(dilated_mask_tensor, info)
        else:
            dilated_mask_np = np.zeros((info['orig_h'], info['orig_w']))
        
        # 预测 Mask 后处理 (1 - mask 是因为 mask 中 0 表示 mark, 1 表示背景)
        pred_mask_np = postprocess_mask(1 - pred_mask, info)
    
    return input_img, output_img, gt_mask, pred_mask_np, dilated_mask_np


def main(args):
    torch.set_grad_enabled(False)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Using device: {device}")
    
    os.makedirs(args.output_dir, exist_ok=True)
    vis_dir = os.path.join(args.output_dir, "vis_1")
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
            
            # 自动寻找同名的 clean 图片
            clean_path = os.path.join(args.clean_dir, filename) if args.clean_dir else None
            
            input_img, output_img, gt_mask, pred_mask, dilated_mask = inference_single_image_with_mask(
                model, skip_vae, diffusion, input_path, clean_path, args, device
            )
            
            # 保存可视化对比（包含所有 6 个子图）
            vis_path = os.path.join(vis_dir, f"{name}_mark_comparison.png")
            visualize_mark_comparison(input_img, output_img, gt_mask, pred_mask, dilated_mask, vis_path)
            
            print(f"Processed: {filename}")
            
        except Exception as e:
            print(f"Error processing {input_path}: {e}")
            import traceback
            traceback.print_exc()
            continue
    
    print(f"\n✅ Mark visualization complete!")
    print(f"   - Visualizations saved to: {vis_dir}")
    print(f"   - Output images saved to: {args.output_dir}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="DiT Mark Removal with Mask Visualization")
    
    parser.add_argument("--input", type=str, required=False, default='./example/marked', 
                        help="Input image path or directory containing marked images")
    parser.add_argument("--clean-dir", type=str, required=False, default='./example/clean', 
                        help="Directory containing clean ground truth images for GT mask calculation")
    parser.add_argument("--output-dir", type=str, default="./vis/mark_visualization_results",
                        help="Output directory for results")
    parser.add_argument("--checkpoint", type=str, required=False, default="./DiT_ckpt/epoch_1000.pt",
                        help="Path to DiT model checkpoint")
    parser.add_argument("--vae-path", type=str, default="./vae/mri_vae",
                        help="Path to base VAE model")
    parser.add_argument("--skip-weights", type=str, default="./vae/tmp/skip_vae_best.pt",
                        help="Path to OptimalSkipVAE trained weights (optional)")
    parser.add_argument("--model", type=str, default="DiT-S/2",
                        help="DiT model architecture")
    parser.add_argument("--image-size", type=int, default=512,
                        help="Input image size")
    parser.add_argument("--vae-scale-factor", type=int, default=4,
                        help="VAE downsampling factor")
    parser.add_argument("--mul-num", type=float, default=1.551750,
                        help="VAE latent scaling factor")
    parser.add_argument("--num-sampling-steps", type=int, default=10,
                        help="Number of diffusion sampling steps")
    
    args = parser.parse_args()
    main(args)