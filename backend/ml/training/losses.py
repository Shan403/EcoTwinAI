"""
losses.py
Configurable loss functions for binary change detection.

Handles class imbalance via:
- BCE + Dice combination (default)
- Optional positive-class weighting in BCE
- Optional focal loss component

All losses operate on logits (raw model output before sigmoid).
"""
import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Optional


class DiceLoss(nn.Module):
    """
    Dice Loss for binary segmentation.
    Operates on probabilities (applies sigmoid internally).
    smooth: prevents division by zero and stabilises training.
    """
    def __init__(self, smooth: float = 1.0):
        super().__init__()
        self.smooth = smooth

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        """
        Args:
            logits: [B, 1, H, W] raw model output
            targets: [B, 1, H, W] binary labels in {0, 1}
        """
        probs = torch.sigmoid(logits)
        probs = probs.view(-1)
        targets = targets.view(-1)
        intersection = (probs * targets).sum()
        dice = (2.0 * intersection + self.smooth) / (probs.sum() + targets.sum() + self.smooth)
        return 1.0 - dice


class FocalLoss(nn.Module):
    """
    Binary Focal Loss for handling class imbalance.
    Focuses training on hard misclassified examples.
    """
    def __init__(self, alpha: float = 0.25, gamma: float = 2.0):
        super().__init__()
        self.alpha = alpha
        self.gamma = gamma

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        """
        Args:
            logits: [B, 1, H, W]
            targets: [B, 1, H, W] in {0, 1}
        """
        bce = F.binary_cross_entropy_with_logits(logits, targets, reduction="none")
        probs = torch.sigmoid(logits)
        p_t = probs * targets + (1 - probs) * (1 - targets)
        alpha_t = self.alpha * targets + (1 - self.alpha) * (1 - targets)
        focal_weight = alpha_t * (1 - p_t) ** self.gamma
        return (focal_weight * bce).mean()


class CombinedLoss(nn.Module):
    """
    Combined BCE + Dice loss for binary change detection.
    Handles class imbalance better than pure BCE.

    Total loss = bce_weight * BCE + dice_weight * Dice

    Args:
        bce_weight: Weight for BCE component (default 0.5)
        dice_weight: Weight for Dice component (default 0.5)
        pos_weight: Positive class weight for BCE (handles imbalance).
                    None = no weighting. Typical range: 2.0-10.0.
        use_focal: Replace BCE with Focal Loss (default False)
        focal_alpha: Focal loss alpha (default 0.25)
        focal_gamma: Focal loss gamma (default 2.0)
    """
    def __init__(
        self,
        bce_weight: float = 0.5,
        dice_weight: float = 0.5,
        pos_weight: Optional[float] = None,
        use_focal: bool = False,
        focal_alpha: float = 0.25,
        focal_gamma: float = 2.0,
    ):
        super().__init__()
        self.bce_weight = bce_weight
        self.dice_weight = dice_weight
        self.use_focal = use_focal
        self.dice_loss = DiceLoss()

        if use_focal:
            self.primary_loss = FocalLoss(alpha=focal_alpha, gamma=focal_gamma)
        else:
            if pos_weight is not None:
                pw = torch.tensor([pos_weight])
                self.bce_loss = nn.BCEWithLogitsLoss(pos_weight=pw)
            else:
                self.bce_loss = nn.BCEWithLogitsLoss()
            self.primary_loss = self.bce_loss

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        """
        Args:
            logits: [B, 1, H, W]
            targets: [B, 1, H, W] in {0, 1}
        Returns:
            scalar loss
        """
        if self.bce_weight > 0:
            # Move pos_weight to same device as logits if needed
            if hasattr(self, 'bce_loss') and hasattr(self.bce_loss, 'pos_weight'):
                if self.bce_loss.pos_weight is not None:
                    self.bce_loss.pos_weight = self.bce_loss.pos_weight.to(logits.device)
            primary = self.primary_loss(logits, targets)
        else:
            primary = torch.tensor(0.0, device=logits.device)

        if self.dice_weight > 0:
            dice = self.dice_loss(logits, targets)
        else:
            dice = torch.tensor(0.0, device=logits.device)

        return self.bce_weight * primary + self.dice_weight * dice

    def get_config(self) -> dict:
        return {
            "bce_weight": self.bce_weight,
            "dice_weight": self.dice_weight,
            "use_focal": self.use_focal,
        }


def estimate_pos_weight(data_root: str, split: str = "train", max_samples: int = 30) -> float:
    """
    Estimate positive class weight from training labels.
    pos_weight = n_negative / n_positive (encourages learning rare change class).
    """
    import os
    import numpy as np

    split_dir = os.path.join(data_root, split)
    cities = sorted([d for d in os.listdir(split_dir) if os.path.isdir(os.path.join(split_dir, d))])[:max_samples]

    n_pos = 0
    n_neg = 0
    for city in cities:
        label = np.load(os.path.join(split_dir, city, "label.npy"))
        n_pos += (label == 1).sum()
        n_neg += (label == 0).sum()

    if n_pos == 0:
        return 1.0
    pos_weight = n_neg / n_pos
    print(f"[Loss] Class balance: pos={n_pos}, neg={n_neg}, pos_weight={pos_weight:.2f}")
    return float(pos_weight)
