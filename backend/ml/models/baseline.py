"""
baseline.py
Simple baseline change detector:
  |pre - post| → small CNN → change probability map

This is the comparison model for the Siamese U-Net.
Uses the same training/evaluation setup for fair comparison.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F


class ConvBnReLU(nn.Module):
    """Conv2d + BatchNorm2d + ReLU block."""
    def __init__(self, in_ch: int, out_ch: int, kernel_size: int = 3, padding: int = 1):
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv2d(in_ch, out_ch, kernel_size, padding=padding, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.block(x)


class BaselineCNN(nn.Module):
    """
    Baseline change detector: computes absolute difference of pre/post images,
    then applies a small CNN to produce a change probability map.

    Input: pre [B, C, H, W] and post [B, C, H, W]
    Output: change probability map [B, 1, H, W] in [0, 1]

    Architecture:
        |pre - post|
             ↓
        Conv(C→32) + BN + ReLU
             ↓
        Conv(32→64) + BN + ReLU
             ↓
        Conv(64→32) + BN + ReLU
             ↓
        Conv(32→1) (logits)
    """

    def __init__(self, in_channels: int = 4, base_channels: int = 32):
        super().__init__()
        self.in_channels = in_channels
        self.base_channels = base_channels
        self.model_name = "BaselineCNN"

        self.encoder = nn.Sequential(
            ConvBnReLU(in_channels, base_channels),
            ConvBnReLU(base_channels, base_channels * 2),
            ConvBnReLU(base_channels * 2, base_channels),
        )
        self.head = nn.Conv2d(base_channels, 1, kernel_size=1)

    def forward(self, pre: torch.Tensor, post: torch.Tensor) -> torch.Tensor:
        """
        Args:
            pre: [B, C, H, W]
            post: [B, C, H, W]
        Returns:
            logits: [B, 1, H, W]  (apply sigmoid for probabilities)
        """
        diff = torch.abs(pre - post)
        feat = self.encoder(diff)
        logits = self.head(feat)
        return logits

    def predict_proba(self, pre: torch.Tensor, post: torch.Tensor) -> torch.Tensor:
        """Returns probability map [B, 1, H, W] in [0, 1]."""
        logits = self.forward(pre, post)
        return torch.sigmoid(logits)

    def get_config(self) -> dict:
        return {
            "model_name": self.model_name,
            "in_channels": self.in_channels,
            "base_channels": self.base_channels,
        }
