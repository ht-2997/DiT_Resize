import torch
import torch.nn as nn
import torch.nn.functional as F
from diffusers.models import AutoencoderKL
from torch.utils.checkpoint import checkpoint
import os

class ResFusionBlock(nn.Module):
    # 【保持你最稳定的拼接重构架构，原封不动】
    def __init__(self, in_channels, out_channels):
        super().__init__()
        self.conv1 = nn.Conv2d(in_channels, out_channels, kernel_size=1, bias=False)
        self.norm1 = nn.GroupNorm(32, out_channels)
        self.conv2 = nn.Conv2d(out_channels, out_channels, kernel_size=3, padding=1, bias=False)
        self.norm2 = nn.GroupNorm(32, out_channels)
        self.conv3 = nn.Conv2d(out_channels, out_channels, kernel_size=3, padding=1, bias=False)
        self.norm3 = nn.GroupNorm(32, out_channels)
        self.conv_out = nn.Conv2d(out_channels, out_channels, kernel_size=1, bias=False)
        self.act = nn.SiLU()
        nn.init.zeros_(self.conv_out.weight)

    def forward(self, x):
        x = self.act(self.norm1(self.conv1(x)))
        res = x
        x = self.act(self.norm2(self.conv2(x)))
        x = self.norm3(self.conv3(x))
        x = self.act(x + res)
        return self.conv_out(x)

class OptimalSkipVAE(nn.Module):
    def __init__(self, pretrained_vae_path: str, device: str = "cuda"):
        super().__init__()
        self.device = device
        
        self.vae = AutoencoderKL.from_pretrained(pretrained_vae_path).to(device)
        self.vae.eval() 
        self.vae.requires_grad_(False)
        self.vae_dtype = self.vae.dtype

        for param in self.vae.encoder.parameters():
            param.requires_grad_(False)
        
        # 🌟 动态获取最完美的对齐通道数
        self.ch_skip_1x, self.ch_skip_2x, self.ch_dec_2x = self._get_layer_channels()
        self.vae_out_channels = self.vae.decoder.conv_out.in_channels
        
        self.skip_adapter = nn.Sequential(
            nn.Conv2d(self.ch_skip_1x, self.vae_out_channels, kernel_size=3, padding=1),
            nn.GroupNorm(32, self.vae_out_channels),
            nn.SiLU()
        ).to(device)
        
        self.fusion_block = ResFusionBlock(self.vae_out_channels * 2, self.vae_out_channels).to(device)
        
        # 此时 gate_in_channels 的计算将极其精准 (128 + 128 + 256 + 256 = 768)
        gate_in_channels = self.vae_out_channels * 2 + self.ch_skip_2x + self.ch_dec_2x
        self.feature_gate = nn.Sequential(
            nn.Conv2d(gate_in_channels, self.vae_out_channels, kernel_size=3, padding=1),
            nn.GroupNorm(32, self.vae_out_channels),
            nn.SiLU(),
            nn.Conv2d(self.vae_out_channels, self.vae_out_channels, kernel_size=3, padding=1),
            nn.GroupNorm(32, self.vae_out_channels),
            nn.SiLU(),
            nn.Conv2d(self.vae_out_channels, 1, kernel_size=3, padding=1),
            nn.Sigmoid()
        ).to(device)

        self.vae.decoder.conv_out.requires_grad_(True)

    def train(self, mode=True):
        super().train(mode)
        self.vae.eval()
        self.vae.decoder.conv_out.train(mode)
        return self

    def _get_layer_channels(self):
        dummy_in = torch.randn(1, 3, 256, 256, dtype=self.vae_dtype).to(self.device)
        with torch.no_grad():
            dummy_latent = self.vae.encode(dummy_in).latent_dist.mode()
            
            # --- Encoder 探测 ---
            x = self.vae.encoder.conv_in(dummy_in)
            skip_1x = x
            for resnet in self.vae.encoder.down_blocks[0].resnets:
                skip_1x = resnet(skip_1x, temb=None)
            skip_1x_ch = skip_1x.shape[1]
            
            x = self.vae.encoder.down_blocks[0](x)
            
            # 🌟 完美截取点 1: down_blocks[1] 执行完 resnets 但还未执行 downsample
            skip_2x = x
            for resnet in self.vae.encoder.down_blocks[1].resnets:
                skip_2x = resnet(skip_2x, temb=None)
            skip_2x_ch = skip_2x.shape[1]
            
            # --- Decoder 探测 ---
            dx = self.vae.decoder.conv_in(dummy_latent)
            dx = self.vae.decoder.mid_block(dx, temb=None)
            
            target_up_idx = len(self.vae.decoder.up_blocks) - 2
            dec_2x_ch = None
            
            for i, block in enumerate(self.vae.decoder.up_blocks):
                if i == target_up_idx:
                    # 🌟 完美截取点 2: up_blocks[-2] 执行完 resnets 但还未执行 upsample
                    temp_dx = dx
                    for resnet in block.resnets:
                        temp_dx = resnet(temp_dx, temb=None)
                    dec_2x_ch = temp_dx.shape[1]
                dx = block(dx)
            
        del dummy_in, dummy_latent, x, skip_1x, skip_2x, dx, temp_dx
        torch.cuda.empty_cache() 
        return skip_1x_ch, skip_2x_ch, dec_2x_ch

    def forward(self, x_marked, z_dit):
        if x_marked.dtype != self.vae_dtype:
            x_marked = x_marked.to(dtype=self.vae_dtype)
        if z_dit.dtype != self.vae_dtype:
            z_dit = z_dit.to(dtype=self.vae_dtype)
            
        with torch.no_grad():
            # ================= 1. Encoder 完美特征提取 =================
            x = self.vae.encoder.conv_in(x_marked)
            skip_1x = x
            for resnet in self.vae.encoder.down_blocks[0].resnets:
                skip_1x = resnet(skip_1x, temb=None)
                
            x = self.vae.encoder.down_blocks[0](x)
            
            # 截取 2x 完美对齐特征 (通道256，大小128x128)
            skip_2x = x
            for resnet in self.vae.encoder.down_blocks[1].resnets:
                skip_2x = resnet(skip_2x, temb=None)

            # ================= 2. Decoder 完美特征提取 =================
            decoder = self.vae.decoder
            x = self.vae.post_quant_conv(z_dit)
            x = decoder.conv_in(x)
            x = decoder.mid_block(x, temb=None)
            
            dec_2x = None
            target_up_idx = len(decoder.up_blocks) - 2
            
            for i, block in enumerate(decoder.up_blocks):
                if i == target_up_idx:
                    temp_x = x
                    for resnet in block.resnets:
                        temp_x = resnet(temp_x, temb=None)
                    dec_2x = temp_x
                x = block(x)
                    
            x_decoder = decoder.conv_norm_out(x)
            x_decoder = decoder.conv_act(x_decoder)

        # ================= 3. 高精度 Mask 融合计算 =================
        skip_features = self.skip_adapter(skip_1x)
        if skip_features.shape[-2:] != x_decoder.shape[-2:]:
            skip_features = F.interpolate(skip_features, size=x_decoder.shape[-2:], mode='bilinear', align_corners=False)
            
        # 此时 skip_2x 和 dec_2x 无论在通道数(256)还是空间大小(128x128)上都是天生完美对齐的！
        # 我们只需要将它们放大到 1x 尺寸 (512x512) 用于拼接计算 Mask
        skip_2x_up = F.interpolate(skip_2x, size=x_decoder.shape[-2:], mode='bilinear', align_corners=False)
        dec_2x_up = F.interpolate(dec_2x, size=x_decoder.shape[-2:], mode='bilinear', align_corners=False)
        
        gate_input = torch.cat([skip_features, x_decoder, skip_2x_up, dec_2x_up], dim=1)
        
        if self.training:
            gate_input.requires_grad_(True) 
            attention_mask = checkpoint(self.feature_gate, gate_input, use_reentrant=False)
        else:
            attention_mask = self.feature_gate(gate_input) 
            
        # ================= 4. 单路纯净重构 =================
        gated_skip_features = skip_features * attention_mask 
        fused_input = torch.cat([x_decoder, gated_skip_features], dim=1)
        
        if self.training:
            fused_input.requires_grad_(True)
            fused_residual = checkpoint(self.fusion_block, fused_input, use_reentrant=False)
        else:
            fused_residual = self.fusion_block(fused_input)
        
        fused_features = x_decoder + fused_residual
        output = self.vae.decoder.conv_out(fused_features)
        
        if self.training:
            return output, attention_mask
        else:
            return output

    # save_weights 和 load_weights 保持原样即可

    def save_weights(self, save_path: str):
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        trainable_state_dict = {
            'skip_adapter': self.skip_adapter.state_dict(),
            'feature_gate': self.feature_gate.state_dict(),
            'fusion_block': self.fusion_block.state_dict(),
            'conv_out': self.vae.decoder.conv_out.state_dict()
        }
        torch.save(trainable_state_dict, save_path)
        print(f"✅ 可训练权重已成功保存至: {save_path}")

    def load_weights(self, load_path: str):
        state_dict = torch.load(load_path, map_location=self.device)
        
        # 定义需要加载的模块
        modules_to_load = {
            'skip_adapter': self.skip_adapter,
            'feature_gate': self.feature_gate,
            'fusion_block': self.fusion_block,
            'conv_out': self.vae.decoder.conv_out
        }
        print("开始加载可训练权重...")
        for key, module in modules_to_load.items():
            if key in state_dict:
                try:
                    module.load_state_dict(state_dict[key], strict=True)
                    print(f"✅ 成功加载: {key}")
                except Exception as e:
                    print(f"⚠️ 跳过加载 {key}: {e}")
            else:
                print(f"⚠️ 权重文件中缺少: {key}，跳过加载")