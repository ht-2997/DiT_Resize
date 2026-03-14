import torch
import torch.nn as nn
import torch.nn.functional as F
from diffusers.models import AutoencoderKL
import os

class ResFusionBlock(nn.Module):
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

            def forward(self, x):
                # 降维
                x = self.act(self.norm1(self.conv1(x)))
                
                # 残差块
                res = x
                x = self.act(self.norm2(self.conv2(x)))
                x = self.norm3(self.conv3(x))
                x = self.act(x + res)
                
                return self.conv_out(x)

class OptimalSkipVAE(nn.Module):
    def __init__(self, pretrained_vae_path: str, device: str = "cuda"):
        super().__init__()
        self.device = device
        
        # 1. 加载并冻结 VAE
        self.vae = AutoencoderKL.from_pretrained(pretrained_vae_path).to(device)
        self.vae.eval() # 初始化时就设为 eval
        self.vae.requires_grad_(False)
        self.vae_dtype = self.vae.dtype

        # 完全冻结 encoder，节省显存
        for param in self.vae.encoder.parameters():
            param.requires_grad_(False)
        
        # 获取特征通道数
        self.skip_channels = self._get_skip_channels()
        self.vae_out_channels = self.vae.decoder.conv_out.in_channels
        
        # 2. 跳跃特征适配层
        self.skip_adapter = nn.Sequential(
            nn.Conv2d(self.skip_channels, self.vae_out_channels, kernel_size=3, padding=1),
            nn.GroupNorm(32, self.vae_out_channels),
            nn.SiLU()
        ).to(device)
        
        # 3. 核心融合模块
        self.fusion_block = ResFusionBlock(self.vae_out_channels * 2, self.vae_out_channels).to(device)
        
        # 空间特征门控：对比干净的深层特征和带 Mark 的浅层特征，输出 0~1 的过滤 Mask
        # 增加了网络深度和感受野，以应对 DiT 预测结果的空间错位和失真
        self.feature_gate = nn.Sequential(
            nn.Conv2d(self.vae_out_channels * 2, self.vae_out_channels, kernel_size=3, padding=1),
            nn.GroupNorm(32, self.vae_out_channels),
            nn.SiLU(),
            # 新增一层 3x3，扩大感受野到 5x5，让网络能看懂局部上下文
            nn.Conv2d(self.vae_out_channels, self.vae_out_channels, kernel_size=3, padding=1),
            nn.GroupNorm(32, self.vae_out_channels),
            nn.SiLU(),
            # 最后用 3x3 替代 1x1 输出 mask，确保边缘平滑
            nn.Conv2d(self.vae_out_channels, 1, kernel_size=3, padding=1),
            nn.Sigmoid()
        ).to(device)

        # 解冻原版的最后一层
        self.vae.decoder.conv_out.requires_grad_(True)

    def train(self, mode=True):
        """覆盖默认的 train() 行为，确保 VAE 主体始终处于 eval 模式"""
        super().train(mode)
        self.vae.eval()
        return self

    def _get_skip_channels(self):
        dummy_in = torch.randn(1, 3, 256, 256, dtype=self.vae_dtype).to(self.device)
        with torch.no_grad():
            x = self.vae.encoder.conv_in(dummy_in)
            for resnet in self.vae.encoder.down_blocks[0].resnets:
                x = resnet(x, temb=None)
            channels = x.shape[1]
        
        del dummy_in, x
        torch.cuda.empty_cache() 
        return channels

    def forward(self, x_marked, z_dit):
        # 自动确保输入数据类型与 VAE 一致
        if x_marked.dtype != self.vae_dtype:
            x_marked = x_marked.to(dtype=self.vae_dtype)
        if z_dit.dtype != self.vae_dtype:
            z_dit = z_dit.to(dtype=self.vae_dtype)
            
        # [前向传播代码与你之前提供的一致...]
        with torch.no_grad():
            x_skip = self.vae.encoder.conv_in(x_marked)
            for resnet in self.vae.encoder.down_blocks[0].resnets:
                x_skip = resnet(x_skip, temb=None)
                
            decoder = self.vae.decoder
            x = self.vae.post_quant_conv(z_dit)
            x = decoder.conv_in(x)
            x = decoder.mid_block(x, temb=None)
            for block in decoder.up_blocks:
                for resnet in block.resnets:
                    x = resnet(x, temb=None)
                if block.upsamplers is not None:
                    for upsampler in block.upsamplers:
                        x = upsampler(x)
            x_decoder = decoder.conv_norm_out(x)
            x_decoder = decoder.conv_act(x_decoder)

        skip_features = self.skip_adapter(x_skip)
        if skip_features.shape[-2:] != x_decoder.shape[-2:]:
            skip_features = F.interpolate(skip_features, size=x_decoder.shape[-2:], mode='bilinear', align_corners=False)
            
        gate_input = torch.cat([skip_features, x_decoder], dim=1)
        attention_mask = self.feature_gate(gate_input) 
        gated_skip_features = skip_features * attention_mask 
        
        fused = torch.cat([x_decoder, gated_skip_features], dim=1)
        fused = self.fusion_block(fused)
        output = self.vae.decoder.conv_out(fused)
        
        if self.training:
            return output, attention_mask
        else:
            return output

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