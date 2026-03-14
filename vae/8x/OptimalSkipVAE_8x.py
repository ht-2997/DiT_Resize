import os

import torch
import torch.nn as nn
import torch.nn.functional as F
from diffusers.models import AutoencoderKL
from torch.utils.checkpoint import checkpoint


def _pick_group_count(num_channels: int) -> int:
    for groups in (32, 16, 8, 4, 2, 1):
        if num_channels % groups == 0:
            return groups
    return 1


class ResFusionBlock(nn.Module):
    def __init__(self, in_channels: int, out_channels: int):
        super().__init__()
        groups = _pick_group_count(out_channels)

        self.conv1 = nn.Conv2d(in_channels, out_channels, kernel_size=1, bias=False)
        self.norm1 = nn.GroupNorm(groups, out_channels)
        self.conv2 = nn.Conv2d(out_channels, out_channels, kernel_size=3, padding=1, bias=False)
        self.norm2 = nn.GroupNorm(groups, out_channels)
        self.conv3 = nn.Conv2d(out_channels, out_channels, kernel_size=3, padding=1, bias=False)
        self.norm3 = nn.GroupNorm(groups, out_channels)
        self.conv_out = nn.Conv2d(out_channels, out_channels, kernel_size=1, bias=False)
        self.act = nn.SiLU()

        # Start from residual=0 so early fusion does not overwrite base composition.
        nn.init.zeros_(self.conv_out.weight)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.act(self.norm1(self.conv1(x)))
        residual = x
        x = self.act(self.norm2(self.conv2(x)))
        x = self.norm3(self.conv3(x))
        x = self.act(x + residual)
        return self.conv_out(x)


class OptimalSkipVAE(nn.Module):
    def __init__(self, pretrained_vae_path: str, device: str = "cuda", weighted_dit: bool = True):
        super().__init__()
        self.device = device
        self.weighted_dit = weighted_dit
        self.alpha_param = nn.Parameter(torch.tensor(0.1, device=device))

        self.vae = AutoencoderKL.from_pretrained(pretrained_vae_path).to(device)
        self.vae.eval()
        self.vae.requires_grad_(False)

        for param in self.vae.encoder.parameters():
            param.requires_grad_(False)

        self.ch_skip_1x, self.ch_skip_2x, self.ch_dec_2x = self._get_layer_channels()
        self.vae_out_channels = self.vae.decoder.conv_out.in_channels
        gn = _pick_group_count(self.vae_out_channels)

        self.skip_adapter = nn.Sequential(
            nn.Conv2d(self.ch_skip_1x, self.vae_out_channels, kernel_size=3, padding=1),
            nn.GroupNorm(gn, self.vae_out_channels),
            nn.SiLU(),
        ).to(device)

        self.fusion_block = ResFusionBlock(6, 3).to(device)

        gate_in_channels = self.vae_out_channels * 2 + self.ch_skip_2x + self.ch_dec_2x
        self.feature_gate = nn.Sequential(
            nn.Conv2d(gate_in_channels, self.vae_out_channels, kernel_size=3, padding=1),
            nn.GroupNorm(gn, self.vae_out_channels),
            nn.SiLU(),
            nn.Conv2d(self.vae_out_channels, self.vae_out_channels, kernel_size=3, padding=1),
            nn.GroupNorm(gn, self.vae_out_channels),
            nn.SiLU(),
            nn.Conv2d(self.vae_out_channels, 1, kernel_size=3, padding=1),
            nn.Sigmoid(),
        ).to(device)

        # Keep the original behavior from the existing skip VAE variants.
        self.vae.decoder.conv_out.requires_grad_(True)

    def train(self, mode: bool = True):
        super().train(mode)
        self.vae.eval()
        self.vae.decoder.conv_out.train(mode)
        return self

    def _get_layer_channels(self):
        vae_dtype = next(self.vae.parameters()).dtype
        dummy_in = torch.randn(1, 3, 256, 256, dtype=vae_dtype, device=self.device)

        with torch.no_grad():
            dummy_latent = self.vae.encode(dummy_in).latent_dist.mode()

            x = self.vae.encoder.conv_in(dummy_in)
            skip_1x = x
            for resnet in self.vae.encoder.down_blocks[0].resnets:
                skip_1x = resnet(skip_1x, temb=None)
            skip_1x_ch = skip_1x.shape[1]

            x = self.vae.encoder.down_blocks[0](x)

            if len(self.vae.encoder.down_blocks) > 1:
                skip_2x = x
                for resnet in self.vae.encoder.down_blocks[1].resnets:
                    skip_2x = resnet(skip_2x, temb=None)
            else:
                skip_2x = x
            skip_2x_ch = skip_2x.shape[1]

            dx = self.vae.decoder.conv_in(dummy_latent)
            dx = self.vae.decoder.mid_block(dx, temb=None)

            target_up_idx = max(len(self.vae.decoder.up_blocks) - 2, 0)
            dec_2x = None
            for i, block in enumerate(self.vae.decoder.up_blocks):
                if i == target_up_idx:
                    temp_dx = dx
                    for resnet in block.resnets:
                        temp_dx = resnet(temp_dx, temb=None)
                    dec_2x = temp_dx
                dx = block(dx)

            if dec_2x is None:
                dec_2x = dx
            dec_2x_ch = dec_2x.shape[1]

        del dummy_in, dummy_latent, x, skip_1x, skip_2x, dx, dec_2x
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        return skip_1x_ch, skip_2x_ch, dec_2x_ch

    @property
    def current_alpha(self) -> torch.Tensor:
        return torch.clamp(self.alpha_param, min=0.0, max=1.0)

    def forward(self, x_marked: torch.Tensor, z_dit: torch.Tensor, alpha=None):
        input_dtype = x_marked.dtype
        vae_dtype = next(self.vae.parameters()).dtype
        if not torch.is_autocast_enabled():
            if x_marked.dtype != vae_dtype:
                x_marked = x_marked.to(dtype=vae_dtype)
            if z_dit.dtype != vae_dtype:
                z_dit = z_dit.to(dtype=vae_dtype)

        with torch.no_grad():
            # Encoder features from the marked input.
            x = self.vae.encoder.conv_in(x_marked)
            skip_1x = x
            for resnet in self.vae.encoder.down_blocks[0].resnets:
                skip_1x = resnet(skip_1x, temb=None)

            x = self.vae.encoder.down_blocks[0](x)
            if len(self.vae.encoder.down_blocks) > 1:
                skip_2x = x
                for resnet in self.vae.encoder.down_blocks[1].resnets:
                    skip_2x = resnet(skip_2x, temb=None)
            else:
                skip_2x = x

            # Decoder features from DiT latent.
            decoder = self.vae.decoder
            x = self.vae.post_quant_conv(z_dit)
            x = decoder.conv_in(x)
            x = decoder.mid_block(x, temb=None)

            dec_2x = None
            target_up_idx = max(len(decoder.up_blocks) - 2, 0)
            for i, block in enumerate(decoder.up_blocks):
                if i == target_up_idx:
                    temp_x = x
                    for resnet in block.resnets:
                        temp_x = resnet(temp_x, temb=None)
                    dec_2x = temp_x
                x = block(x)

            if dec_2x is None:
                dec_2x = x
            x_decoder = decoder.conv_norm_out(x)
            x_decoder = decoder.conv_act(x_decoder)

        # Compute mask from multi-scale skip and decoder cues.
        skip_features = self.skip_adapter(skip_1x)
        if skip_features.shape[-2:] != x_decoder.shape[-2:]:
            skip_features = F.interpolate(skip_features, size=x_decoder.shape[-2:], mode="bilinear", align_corners=False)

        skip_2x_up = F.interpolate(skip_2x, size=x_decoder.shape[-2:], mode="bilinear", align_corners=False)
        dec_2x_up = F.interpolate(dec_2x, size=x_decoder.shape[-2:], mode="bilinear", align_corners=False)
        gate_input = torch.cat([skip_features, x_decoder, skip_2x_up, dec_2x_up], dim=1)

        if self.training:
            attention_mask = checkpoint(self.feature_gate, gate_input, use_reentrant=False)
        else:
            attention_mask = self.feature_gate(gate_input)

        # Blend: background from input, mark region from VAE decode.
        vae_decoded = self.vae.decoder.conv_out(x_decoder)
        bg_preserved = x_marked * attention_mask

        alpha_val = alpha if alpha is not None else self.current_alpha
        if self.weighted_dit:
            weight_vae = 1.0 - (1.0 - alpha_val) * attention_mask
            mark_generated = vae_decoded * weight_vae
        else:
            weight_vae = 1.0 - attention_mask
            mark_generated = vae_decoded * weight_vae

        base_image = bg_preserved + mark_generated
        fused_input = torch.cat([mark_generated, bg_preserved], dim=1)

        if self.training:
            fused_residual = checkpoint(self.fusion_block, fused_input, use_reentrant=False)
        else:
            fused_residual = self.fusion_block(fused_input)

        output = base_image + fused_residual

        if output.dtype != input_dtype:
            output = output.to(dtype=input_dtype)
            attention_mask = attention_mask.to(dtype=input_dtype)

        if self.training:
            return output, attention_mask
        return output

    def save_weights(self, save_path: str):
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        trainable_state_dict = {
            "skip_adapter": self.skip_adapter.state_dict(),
            "feature_gate": self.feature_gate.state_dict(),
            "fusion_block": self.fusion_block.state_dict(),
            "conv_out": self.vae.decoder.conv_out.state_dict(),
            "alpha_param": self.alpha_param.detach().cpu(),
        }
        torch.save(trainable_state_dict, save_path)
        print(f"Saved skip-fusion weights to: {save_path}")

    def load_weights(self, load_path: str):
        state_dict = torch.load(load_path, map_location=self.device)
        modules_to_load = {
            "skip_adapter": self.skip_adapter,
            "feature_gate": self.feature_gate,
            "fusion_block": self.fusion_block,
            "conv_out": self.vae.decoder.conv_out,
        }

        print(f"Loading skip-fusion weights from: {load_path}")
        for key, module in modules_to_load.items():
            if key not in state_dict:
                print(f"[skip] missing key in checkpoint: {key}")
                continue

            try:
                module.load_state_dict(state_dict[key], strict=True)
                print(f"[ok] loaded {key} (strict)")
            except Exception as exc:
                incompatible = module.load_state_dict(state_dict[key], strict=False)
                print(
                    f"[warn] partial load for {key}: {exc}; "
                    f"missing={len(incompatible.missing_keys)}, unexpected={len(incompatible.unexpected_keys)}"
                )

        if "alpha_param" in state_dict:
            alpha_val = state_dict["alpha_param"]
            if isinstance(alpha_val, torch.Tensor):
                alpha_tensor = alpha_val.to(device=self.alpha_param.device, dtype=self.alpha_param.dtype)
                if alpha_tensor.numel() == 1:
                    self.alpha_param.data.copy_(alpha_tensor.reshape(()))
                else:
                    self.alpha_param.data.copy_(alpha_tensor.view(-1)[0])
            else:
                self.alpha_param.data.fill_(float(alpha_val))
            print(f"[ok] loaded alpha_param={self.alpha_param.item():.4f}")
        else:
            print(f"[skip] missing alpha_param; using default={self.alpha_param.item():.4f}")
