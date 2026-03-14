import torch
import torch.nn as nn
import torch.nn.functional as F
from diffusers.models import AutoencoderKL
from torch.utils.checkpoint import checkpoint
import os


class ResFusionBlock(nn.Module):
    def __init__(self, in_channels, out_channels):
        super().__init__()
        groups = 32 if out_channels >= 32 and out_channels % 32 == 0 else 1
        self.conv1 = nn.Conv2d(in_channels, out_channels, kernel_size=1, bias=False)
        self.norm1 = nn.GroupNorm(groups, out_channels)
        self.conv2 = nn.Conv2d(out_channels, out_channels, kernel_size=3, padding=1, bias=False)
        self.norm2 = nn.GroupNorm(groups, out_channels)
        self.conv3 = nn.Conv2d(out_channels, out_channels, kernel_size=3, padding=1, bias=False)
        self.norm3 = nn.GroupNorm(groups, out_channels)
        self.conv_out = nn.Conv2d(out_channels, out_channels, kernel_size=1, bias=False)
        self.act = nn.SiLU()

        # 🌟 极其重要：恢复0初始化！这保证了在最开始没有残差干扰 base_image 完美的底色
        nn.init.zeros_(self.conv_out.weight)

    def forward(self, x):
        x = self.act(self.norm1(self.conv1(x)))
        res = x
        x = self.act(self.norm2(self.conv2(x)))
        x = self.norm3(self.conv3(x))
        x = self.act(x + res)
        return self.conv_out(x)


class OptimalSkipVAE(nn.Module):
    def __init__(self, pretrained_vae_path: str, device: str = "cuda", weighted_dit: bool = True):
        super().__init__()
        self.device = device
        self.weighted_dit = weighted_dit

        self.vae = AutoencoderKL.from_pretrained(pretrained_vae_path).to(device)
        self.vae.eval()
        self.vae.requires_grad_(False)
        self.vae_dtype = self.vae.dtype

        for param in self.vae.encoder.parameters():
            param.requires_grad_(False)

        self.ch_skip_1x, self.ch_skip_2x, self.ch_dec_2x = self._get_layer_channels()
        self.vae_out_channels = self.vae.decoder.conv_out.in_channels

        self.skip_adapter = nn.Sequential(
            nn.Conv2d(self.ch_skip_1x, self.vae_out_channels, kernel_size=3, padding=1),
            nn.GroupNorm(32, self.vae_out_channels),
            nn.SiLU()
        ).to(device)

        self.fusion_block = ResFusionBlock(6, 3).to(device)

        # ========== Feature pyramid mask prediction ==========
        # 2x coarse mask predictor: encoder-only features
        gate_2x_in_channels = self.ch_skip_2x
        self.feature_gate_2x = nn.Sequential(
            nn.Conv2d(gate_2x_in_channels, self.vae_out_channels, kernel_size=3, padding=1),
            nn.GroupNorm(32, self.vae_out_channels),
            nn.SiLU(),
            nn.Conv2d(self.vae_out_channels, self.vae_out_channels, kernel_size=3, padding=1),
            nn.GroupNorm(32, self.vae_out_channels),
            nn.SiLU(),
            nn.Conv2d(self.vae_out_channels, 1, kernel_size=3, padding=1),
            nn.Sigmoid()
        ).to(device)

        # 1x fine mask predictor: 1x features + upsampled 2x features
        gate_1x_in_channels = self.vae_out_channels * 2 + self.ch_skip_2x + self.ch_dec_2x
        self.feature_gate_1x = nn.Sequential(
            nn.Conv2d(gate_1x_in_channels, self.vae_out_channels, kernel_size=3, padding=1),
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

    def _compute_pyramid_masks(self, skip_1x, skip_2x, dec_2x, x_decoder):
        """
        计算特征金字塔的两个层级 mask
        返回: (mask_2x, mask_1x) 都是 [B, 1, H, W] 的概率预测
        """
        # ========== 2x coarse prediction (encoder-only) ==========
        gate_input_2x = skip_2x
        if self.training:
            gate_input_2x.requires_grad_(True)
            mask_2x = checkpoint(self.feature_gate_2x, gate_input_2x, use_reentrant=False)
        else:
            mask_2x = self.feature_gate_2x(gate_input_2x)

        # ========== 原图尺度的精细预测 ==========
        skip_features = self.skip_adapter(skip_1x)
        if skip_features.shape[-2:] != x_decoder.shape[-2:]:
            skip_features = F.interpolate(skip_features, size=x_decoder.shape[-2:], mode='bilinear',
                                          align_corners=False)

        # Restore 4-branch 1x gate input for single-variable ablation.
        skip_2x_up = F.interpolate(skip_2x, size=x_decoder.shape[-2:], mode='bilinear', align_corners=False)
        dec_2x_up = F.interpolate(dec_2x, size=x_decoder.shape[-2:], mode='bilinear', align_corners=False)
        gate_input_1x = torch.cat([skip_features, x_decoder, skip_2x_up, dec_2x_up], dim=1)

        if self.training:
            gate_input_1x.requires_grad_(True)
            mask_1x = checkpoint(self.feature_gate_1x, gate_input_1x, use_reentrant=False)
        else:
            mask_1x = self.feature_gate_1x(gate_input_1x)

        return mask_2x, mask_1x

    def _get_layer_channels(self):
        dummy_in = torch.randn(1, 3, 256, 256, dtype=self.vae_dtype).to(self.device)
        with torch.no_grad():
            dummy_latent = self.vae.encode(dummy_in).latent_dist.mode()

            x = self.vae.encoder.conv_in(dummy_in)
            skip_1x = x
            for resnet in self.vae.encoder.down_blocks[0].resnets:
                skip_1x = resnet(skip_1x, temb=None)
            skip_1x_ch = skip_1x.shape[1]

            x = self.vae.encoder.down_blocks[0](x)

            skip_2x = x
            for resnet in self.vae.encoder.down_blocks[1].resnets:
                skip_2x = resnet(skip_2x, temb=None)
            skip_2x_ch = skip_2x.shape[1]

            dx = self.vae.decoder.conv_in(dummy_latent)
            dx = self.vae.decoder.mid_block(dx, temb=None)

            target_up_idx = len(self.vae.decoder.up_blocks) - 2
            dec_2x_ch = None

            for i, block in enumerate(self.vae.decoder.up_blocks):
                if i == target_up_idx:
                    temp_dx = dx
                    for resnet in block.resnets:
                        temp_dx = resnet(temp_dx, temb=None)
                    dec_2x_ch = temp_dx.shape[1]
                dx = block(dx)

        del dummy_in, dummy_latent, x, skip_1x, skip_2x, dx, temp_dx
        torch.cuda.empty_cache()
        return skip_1x_ch, skip_2x_ch, dec_2x_ch

    def forward(self, x_marked, z_dit, alpha=0.03):
        if x_marked.dtype != self.vae_dtype:
            x_marked = x_marked.to(dtype=self.vae_dtype)
        if z_dit.dtype != self.vae_dtype:
            z_dit = z_dit.to(dtype=self.vae_dtype)

        with torch.no_grad():
            # ================= 1. Encoder =================
            x = self.vae.encoder.conv_in(x_marked)
            skip_1x = x
            for resnet in self.vae.encoder.down_blocks[0].resnets:
                skip_1x = resnet(skip_1x, temb=None)

            x = self.vae.encoder.down_blocks[0](x)

            skip_2x = x
            for resnet in self.vae.encoder.down_blocks[1].resnets:
                skip_2x = resnet(skip_2x, temb=None)

            # ================= 2. Decoder =================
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

        # ================= 3. 特征金字塔 Mask 计算 =================
        mask_2x, attention_mask = self._compute_pyramid_masks(skip_1x, skip_2x, dec_2x, x_decoder)

        # ================= 4. 基于 [1=背景, 0=Mark] 逻辑的图像级融合 =================
        vae_decoded = self.vae.decoder.conv_out(x_decoder)

        # 1. 保留的原图 (当 mask 趋近 1 时全保留，mask 趋近 0 时挖空)
        bg_preserved = x_marked * attention_mask

        # 2. 生成的 VAE 图
        if self.weighted_dit:
            # 当 mask=0(Mark) 时，权重为 1.0；当 mask=1(背景) 时，权重为 alpha
            weight_vae = 1.0 - (1.0 - alpha) * attention_mask
            mark_generated = vae_decoded * weight_vae
        else:
            # 不采用软边界底色时：当 mask=0(Mark)时权重为1，mask=1(背景)时权重为0
            weight_vae = 1.0 - attention_mask
            mark_generated = vae_decoded * weight_vae

        # 3. 构造完美的物理基底图
        base_image = bg_preserved + mark_generated

        # 4. 拼接送入融合网络计算残差
        fused_input = torch.cat([mark_generated, bg_preserved], dim=1)

        if self.training:
            fused_input.requires_grad_(True)
            fused_residual = checkpoint(self.fusion_block, fused_input, use_reentrant=False)
        else:
            fused_residual = self.fusion_block(fused_input)

        # 5. 最终输出: 物理基底 + 修补残差
        output = base_image + fused_residual

        if self.training:
            return output, attention_mask, mask_2x
        else:
            return output

    def forward_2x(self, x_marked_1024, z_dit_512, alpha=0.03):
        """
        2x 分辨率处理：
        - 输入图像: 1024x1024
        - DiT latent: 512x512 (下采样到 512 后输入 DiT)
        - mask 上采样到 1024
        - VAE 输出上采样到 1024
        - 与原图加权融合输出 1024
        """
        if x_marked_1024.dtype != self.vae_dtype:
            x_marked_1024 = x_marked_1024.to(dtype=self.vae_dtype)
        if z_dit_512.dtype != self.vae_dtype:
            z_dit_512 = z_dit_512.to(dtype=self.vae_dtype)

        # 1. 将 1024 图像下采样到 512 用于 VAE 处理
        x_marked_512 = F.interpolate(x_marked_1024, size=(512, 512), mode='bilinear', align_corners=False)

        with torch.no_grad():
            # ================= 1. Encoder 特征提取 (512) =================
            x = self.vae.encoder.conv_in(x_marked_512)
            skip_1x = x
            for resnet in self.vae.encoder.down_blocks[0].resnets:
                skip_1x = resnet(skip_1x, temb=None)

            x = self.vae.encoder.down_blocks[0](x)
            skip_2x = x
            for resnet in self.vae.encoder.down_blocks[1].resnets:
                skip_2x = resnet(skip_2x, temb=None)

            # ================= 2. Decoder 特征提取 (512) =================
            decoder = self.vae.decoder
            x = self.vae.post_quant_conv(z_dit_512)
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

        # ================= 3. 特征金字塔 Mask 计算 (512) =================
        mask_2x_512, attention_mask_512 = self._compute_pyramid_masks(skip_1x, skip_2x, dec_2x, x_decoder)

        # ================= 4. 上采样到 1024 进行融合 =================
        # 1. VAE 解码输出 (512) 上采样到 1024
        vae_decoded_512 = self.vae.decoder.conv_out(x_decoder)
        vae_decoded_1024 = F.interpolate(vae_decoded_512, size=(1024, 1024), mode='bilinear', align_corners=False)

        # 2. Mask 上采样到 1024
        attention_mask_1024 = F.interpolate(attention_mask_512, size=(1024, 1024), mode='bilinear', align_corners=False)
        mask_2x_1024 = F.interpolate(mask_2x_512, size=(1024, 1024), mode='bilinear', align_corners=False)

        # 3. 基于 [1=背景, 0=Mark] 逻辑的图像级融合（与 forward 保持一致）
        # 保留的原图 (当 mask 趋近 1 时全保留，mask 趋近 0 时挖空)
        bg_preserved_1024 = x_marked_1024 * attention_mask_1024

        # 生成的 VAE 图
        if self.weighted_dit:
            weight_vae = 1.0 - (1.0 - alpha) * attention_mask_1024
            mark_generated_1024 = vae_decoded_1024 * weight_vae
        else:
            weight_vae = 1.0 - attention_mask_1024
            mark_generated_1024 = vae_decoded_1024 * weight_vae

        # 4. 构造物理基底图
        base_image_1024 = bg_preserved_1024 + mark_generated_1024

        # 5. 拼接送入融合网络
        fused_input_1024 = torch.cat([mark_generated_1024, bg_preserved_1024], dim=1)

        if self.training:
            fused_input_1024.requires_grad_(True)
            fused_residual_1024 = checkpoint(self.fusion_block, fused_input_1024, use_reentrant=False)
        else:
            fused_residual_1024 = self.fusion_block(fused_input_1024)

        # 6. 最终输出
        output_1024 = base_image_1024 + fused_residual_1024

        if self.training:
            return output_1024, attention_mask_1024, mask_2x_1024
        else:
            return output_1024, attention_mask_1024, base_image_1024, fused_residual_1024

    def save_weights(self, save_path: str):
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        trainable_state_dict = {
            'skip_adapter': self.skip_adapter.state_dict(),
            'feature_gate_2x': self.feature_gate_2x.state_dict(),
            'feature_gate_1x': self.feature_gate_1x.state_dict(),
            'fusion_block': self.fusion_block.state_dict(),
            'conv_out': self.vae.decoder.conv_out.state_dict()
        }
        torch.save(trainable_state_dict, save_path)
        print(f"[ok] saved trainable weights to: {save_path}")

    def load_weights(self, load_path: str):
        state_dict = torch.load(load_path, map_location=self.device)
        modules_to_load = {
            'skip_adapter': self.skip_adapter,
            'feature_gate_2x': self.feature_gate_2x,
            'feature_gate_1x': self.feature_gate_1x,
            'fusion_block': self.fusion_block,
            'conv_out': self.vae.decoder.conv_out
        }
        print("[info] loading trainable weights...")
        for key, module in modules_to_load.items():
            if key in state_dict:
                try:
                    module.load_state_dict(state_dict[key], strict=True)
                    print(f"[ok] loaded: {key}")
                except Exception as e:
                    print(f"[skip] failed to load {key}: {e}")
            else:
                print(f"[skip] missing key in checkpoint: {key}")
