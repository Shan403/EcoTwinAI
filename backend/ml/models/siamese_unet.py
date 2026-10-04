"""
siamese_unet.py
Lightweight Siamese U-Net for binary satellite change detection.

Architecture overview (IEEE-defensible):

  PRE IMAGE [B, C, H, W]       POST IMAGE [B, C, H, W]
       |                              |
  ┌────▼────────────────────────────▼────┐
  │        SHARED ENCODER (weights shared)│
  │   enc1: Conv(C→32) + BN + ReLU       │
  │   enc2: Conv(32→64) + BN + ReLU      │
  │   enc3: Conv(64→128) + BN + ReLU     │
  └──────────┬───────────────┬───────────┘
             │               │
             ▼               ▼
       pre_feats[3]    post_feats[3]  (multi-scale)
             │               │
             └───── ABS DIFF ─────┘
                      │  (multi-scale)
               ┌──────┼──────┐
           diff_s1  diff_s2  diff_s3
               │      │      │
         ┌─────▼──────▼──────▼──────┐
         │   DECODER with skip conn │
         │  dec3: up + concat(diff3)│
         │  dec2: up + concat(diff2)│
         │  dec1: up + concat(diff1)│
         └───────────┬──────────────┘
                     │
               head: Conv→1 (logits)
                     │
                  SIGMOID
                     │
            change probability [B,1,H,W]

Key design principles:
- Shared encoder weights for both pre and post images
- Multi-scale absolute feature differences as change signal
- Dropout layers for MC Dropout uncertainty estimation
- Lightweight enough for CPU/student GPU training
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import List, Tuple, Dict, Optional


class SqueezeExcitation(nn.Module):
    """Channel attention: Squeeze-and-Excitation block."""
    def __init__(self, channels: int, reduction: int = 8):
        super().__init__()
        self.se = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Flatten(),
            nn.Linear(channels, max(channels // reduction, 4)),
            nn.ReLU(inplace=True),
            nn.Linear(max(channels // reduction, 4), channels),
            nn.Sigmoid(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        w = self.se(x).view(x.shape[0], x.shape[1], 1, 1)
        return x * w


class ConvBnReLU(nn.Module):
    """Conv2d + BatchNorm2d + ReLU."""
    def __init__(self, in_ch: int, out_ch: int, kernel_size: int = 3, padding: int = 1):
        super().__init__()
        self.conv = nn.Conv2d(in_ch, out_ch, kernel_size, padding=padding, bias=False)
        self.bn = nn.BatchNorm2d(out_ch)
        self.relu = nn.ReLU(inplace=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.relu(self.bn(self.conv(x)))


class EncoderBlock(nn.Module):
    """Double conv + optional pooling. Returns features before and after pooling."""
    def __init__(self, in_ch: int, out_ch: int):
        super().__init__()
        self.conv1 = ConvBnReLU(in_ch, out_ch)
        self.conv2 = ConvBnReLU(out_ch, out_ch)
        self.pool = nn.MaxPool2d(2)

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """Returns (pooled, skip) where skip is before pooling."""
        skip = self.conv2(self.conv1(x))
        pooled = self.pool(skip)
        return pooled, skip


class DecoderBlock(nn.Module):
    """Upsample + concatenate skip connection + double conv + SE attention."""
    def __init__(self, in_ch: int, skip_ch: int, out_ch: int):
        super().__init__()
        self.up = nn.Upsample(scale_factor=2, mode="bilinear", align_corners=True)
        self.conv = nn.Sequential(
            ConvBnReLU(in_ch + skip_ch, out_ch),
            ConvBnReLU(out_ch, out_ch),
        )
        self.se = SqueezeExcitation(out_ch)

    def forward(self, x: torch.Tensor, skip: torch.Tensor) -> torch.Tensor:
        x = self.up(x)
        if x.shape[-2:] != skip.shape[-2:]:
            x = F.interpolate(x, size=skip.shape[-2:], mode="bilinear", align_corners=True)
        x = torch.cat([x, skip], dim=1)
        return self.se(self.conv(x))


class SharedEncoder(nn.Module):
    """
    Lightweight shared encoder used for BOTH pre and post images.
    Produces multi-scale feature maps.

    Scale 1: H x W       → 32 channels   (before pool)
    Scale 2: H/2 x W/2   → 64 channels   (before pool)
    Scale 3: H/4 x W/4   → 128 channels  (before pool)
    Bottleneck: H/8 x W/8 → 256 channels
    """
    def __init__(self, in_channels: int = 4, base_ch: int = 32):
        super().__init__()
        self.enc1 = EncoderBlock(in_channels, base_ch)
        self.enc2 = EncoderBlock(base_ch, base_ch * 2)
        self.enc3 = EncoderBlock(base_ch * 2, base_ch * 4)
        # Bottleneck (no pooling)
        self.bottleneck = nn.Sequential(
            ConvBnReLU(base_ch * 4, base_ch * 8),
            ConvBnReLU(base_ch * 8, base_ch * 8),
        )

    def forward(self, x: torch.Tensor) -> Dict[str, torch.Tensor]:
        """
        Returns dict with:
          's1': skip at scale 1 (full res)
          's2': skip at scale 2 (1/2 res)
          's3': skip at scale 3 (1/4 res)
          'bottleneck': (1/8 res)
        """
        p1, s1 = self.enc1(x)
        p2, s2 = self.enc2(p1)
        p3, s3 = self.enc3(p2)
        bn = self.bottleneck(p3)
        return {"s1": s1, "s2": s2, "s3": s3, "bottleneck": bn}


class SiameseUNet(nn.Module):
    """
    Siamese U-Net for binary change detection.

    Uses a shared encoder for both pre and post images.
    Computes absolute feature differences at multiple scales.
    Decodes with skip connections to produce a change probability map.

    MC Dropout is enabled during uncertainty inference by keeping
    dropout in eval mode manually (use enable_mc_dropout()).
    """

    def __init__(
        self,
        in_channels: int = 4,
        base_ch: int = 32,
        dropout_rate: float = 0.3,
    ):
        super().__init__()
        self.in_channels = in_channels
        self.base_ch = base_ch
        self.dropout_rate = dropout_rate
        self.model_name = "SiameseUNet"

        # Shared encoder (same weights for pre and post)
        self.encoder = SharedEncoder(in_channels, base_ch)

        # Bottleneck channels = base_ch * 8
        bn_ch = base_ch * 8
        s3_ch = base_ch * 4
        s2_ch = base_ch * 2
        s1_ch = base_ch

        # Change fusion: concat(pre_feat, post_feat, abs_diff) → richer signal
        # Each skip concatenation: 3 × skip_ch → projected to skip_ch
        self.fuse3 = ConvBnReLU(s3_ch * 3, s3_ch)  # concat pre+post+diff → s3
        self.fuse2 = ConvBnReLU(s2_ch * 3, s2_ch)
        self.fuse1 = ConvBnReLU(s1_ch * 3, s1_ch)
        self.fuse_bn = ConvBnReLU(bn_ch * 3, bn_ch)

        # Decoder with SE attention
        self.dec3 = DecoderBlock(bn_ch, s3_ch, s3_ch)
        self.dec2 = DecoderBlock(s3_ch, s2_ch, s2_ch)
        self.dec1 = DecoderBlock(s2_ch, s1_ch, s1_ch)

        # Dropout for MC Dropout uncertainty
        self.dropout = nn.Dropout2d(p=dropout_rate)

        # Deeper output head with residual
        head_mid = max(s1_ch, 16)
        self.head = nn.Sequential(
            ConvBnReLU(s1_ch, head_mid),
            nn.Dropout2d(p=dropout_rate * 0.5),
            ConvBnReLU(head_mid, head_mid // 2),
            nn.Conv2d(head_mid // 2, 1, kernel_size=1),
        )

    def _encode(self, x: torch.Tensor) -> Dict[str, torch.Tensor]:
        """Encode a single image through the shared encoder."""
        return self.encoder(x)

    def forward(self, pre: torch.Tensor, post: torch.Tensor) -> torch.Tensor:
        """
        Args:
            pre:  [B, C, H, W] pre-event image
            post: [B, C, H, W] post-event image
        Returns:
            logits: [B, 1, H, W]  (sigmoid → change probability)
        """
        # Encode both images with SHARED weights
        pre_feats = self._encode(pre)
        post_feats = self._encode(post)

        # Richer fusion: concat(pre, post, |diff|) instead of abs-diff only
        # This preserves both relative change and absolute feature context
        diff_s1 = torch.abs(pre_feats["s1"] - post_feats["s1"])
        diff_s2 = torch.abs(pre_feats["s2"] - post_feats["s2"])
        diff_s3 = torch.abs(pre_feats["s3"] - post_feats["s3"])
        diff_bn = torch.abs(pre_feats["bottleneck"] - post_feats["bottleneck"])

        skip_s1 = self.fuse1(torch.cat([pre_feats["s1"], post_feats["s1"], diff_s1], dim=1))
        skip_s2 = self.fuse2(torch.cat([pre_feats["s2"], post_feats["s2"], diff_s2], dim=1))
        skip_s3 = self.fuse3(torch.cat([pre_feats["s3"], post_feats["s3"], diff_s3], dim=1))
        bottleneck = self.fuse_bn(torch.cat([pre_feats["bottleneck"], post_feats["bottleneck"], diff_bn], dim=1))

        # Decode with SE-attended skip connections
        d3 = self.dec3(bottleneck, skip_s3)
        d3 = self.dropout(d3)

        d2 = self.dec2(d3, skip_s2)
        d2 = self.dropout(d2)

        d1 = self.dec1(d2, skip_s1)

        logits = self.head(d1)
        return logits

    def predict_proba(self, pre: torch.Tensor, post: torch.Tensor) -> torch.Tensor:
        """Returns probability map [B, 1, H, W] in [0, 1]."""
        return torch.sigmoid(self.forward(pre, post))

    def enable_mc_dropout(self):
        """Enable dropout during inference for MC Dropout uncertainty estimation."""
        for module in self.modules():
            if isinstance(module, (nn.Dropout, nn.Dropout2d)):
                module.train()

    def get_config(self) -> dict:
        return {
            "model_name": self.model_name,
            "in_channels": self.in_channels,
            "base_ch": self.base_ch,
            "dropout_rate": self.dropout_rate,
        }

    def count_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters() if p.requires_grad)


def build_model(model_type: str = "siamese", in_channels: int = 4, base_ch: int = 32, **kwargs):
    """Factory function to create models by type."""
    if model_type == "siamese":
        return SiameseUNet(in_channels=in_channels, base_ch=base_ch, **kwargs)
    elif model_type == "baseline":
        from .baseline import BaselineCNN
        return BaselineCNN(in_channels=in_channels, base_channels=base_ch)
    else:
        raise ValueError(f"Unknown model type: {model_type}")
