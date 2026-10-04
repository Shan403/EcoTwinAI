"""
mc_dropout.py
Monte Carlo Dropout uncertainty estimation for the Siamese U-Net.

MC Dropout performs multiple stochastic forward passes with dropout ENABLED
during inference. The variance across passes estimates model uncertainty.

IMPORTANT CAVEATS (must be displayed in UI):
- This estimates MODEL UNCERTAINTY, not ground-truth confidence
- MC Dropout uncertainty reflects model parameter uncertainty (epistemic uncertainty)
- It does not guarantee calibrated probability estimates
- It should not be called "ground-truth confidence"

Reference: Gal & Ghahramani, 2016. "Dropout as a Bayesian Approximation."
"""
import numpy as np
import torch
import torch.nn as nn
from typing import Dict, Optional, Tuple
import matplotlib.pyplot as plt
import matplotlib
matplotlib.use("Agg")


class MCDropoutInference:
    """
    Monte Carlo Dropout uncertainty estimation.

    Enables dropout during inference and performs N stochastic forward passes.
    Computes:
    - mean probability map
    - variance map (proxy for uncertainty)
    - standard deviation map
    - reliable change map (abstention on uncertain pixels)

    Usage:
        mc = MCDropoutInference(model, n_passes=20, device=device)
        result = mc.predict_with_uncertainty(pre, post, threshold=0.5)
    """

    def __init__(
        self,
        model: nn.Module,
        n_passes: int = 20,
        device: Optional[torch.device] = None,
    ):
        self.model = model
        self.n_passes = n_passes
        self.device = device or torch.device("cpu")
        print(f"[MCDropout] Initialized with {n_passes} stochastic passes")

    def predict_with_uncertainty(
        self,
        pre: torch.Tensor,
        post: torch.Tensor,
        threshold: float = 0.5,
        uncertainty_threshold: float = 0.1,
    ) -> Dict[str, np.ndarray]:
        """
        Run N stochastic forward passes and compute uncertainty.

        Args:
            pre: [B, C, H, W] pre-event image
            post: [B, C, H, W] post-event image
            threshold: Decision threshold for change/no-change
            uncertainty_threshold: Std above which a pixel is "UNCERTAIN"

        Returns:
            Dict containing:
            - 'mean_prob': [H, W] mean probability map
            - 'variance': [H, W] variance across passes
            - 'std': [H, W] standard deviation
            - 'change_map': [H, W] binary {0, 1} at threshold
            - 'reliable_change': [H, W] values in {0=no_change, 1=change, 2=uncertain}
            - 'uncertainty_label': string description
            - 'n_passes': int
        """
        self.model.eval()

        # Enable dropout layers only (keep BN in eval mode)
        if hasattr(self.model, "enable_mc_dropout"):
            self.model.enable_mc_dropout()
        else:
            # Fallback: enable all dropout layers
            for m in self.model.modules():
                if isinstance(m, (nn.Dropout, nn.Dropout2d)):
                    m.train()

        pre = pre.to(self.device)
        post = post.to(self.device)

        all_probs = []
        with torch.no_grad():
            for i in range(self.n_passes):
                logits = self.model(pre, post)  # [B, 1, H, W]
                probs = torch.sigmoid(logits)   # [B, 1, H, W]
                all_probs.append(probs.cpu().numpy())

        # Stack: [N_passes, B, 1, H, W]
        all_probs_np = np.stack(all_probs, axis=0)

        # Squeeze batch and channel dims (assume B=1)
        # Shape: [N_passes, H, W]
        all_probs_np = all_probs_np[:, 0, 0, :, :]

        mean_prob = all_probs_np.mean(axis=0)     # [H, W]
        variance = all_probs_np.var(axis=0)       # [H, W]
        std = all_probs_np.std(axis=0)             # [H, W]

        # Binary change map (using mean probability)
        change_map = (mean_prob >= threshold).astype(np.uint8)

        # Reliable change map (abstention)
        # 0 = NO CHANGE (reliable)
        # 1 = CHANGE (reliable)
        # 2 = UNCERTAIN
        reliable_change = np.zeros_like(change_map)
        high_uncertainty = std > uncertainty_threshold
        reliable_change[~high_uncertainty & (mean_prob >= threshold)] = 1  # reliable change
        reliable_change[~high_uncertainty & (mean_prob < threshold)] = 0   # reliable no change
        reliable_change[high_uncertainty] = 2                                # uncertain

        # Summary statistics
        n_total = mean_prob.size
        n_change = int((change_map == 1).sum())
        n_uncertain = int((reliable_change == 2).sum())
        n_reliable_change = int((reliable_change == 1).sum())

        return {
            "mean_prob": mean_prob,
            "variance": variance,
            "std": std,
            "change_map": change_map,
            "reliable_change": reliable_change,
            "n_passes": self.n_passes,
            "threshold": threshold,
            "uncertainty_threshold": uncertainty_threshold,
            "stats": {
                "n_total": n_total,
                "n_change": n_change,
                "n_uncertain": n_uncertain,
                "n_reliable_change": n_reliable_change,
                "pct_change": float(n_change / n_total * 100),
                "pct_uncertain": float(n_uncertain / n_total * 100),
                "mean_uncertainty": float(std.mean()),
                "max_uncertainty": float(std.max()),
            },
            "uncertainty_label": "MODEL UNCERTAINTY (MC Dropout)",
            "caveat": (
                "Model uncertainty estimated using Monte Carlo Dropout. "
                "This reflects epistemic (parameter) uncertainty, not ground-truth confidence."
            ),
        }

    def save_visualization(
        self,
        result: Dict,
        pre_rgb: np.ndarray,
        post_rgb: np.ndarray,
        save_path: str,
    ):
        """Save a 4-panel uncertainty visualization."""
        fig, axes = plt.subplots(1, 4, figsize=(16, 4))
        fig.suptitle("MC Dropout Uncertainty Analysis\n(Model uncertainty, not ground-truth confidence)", fontsize=10)

        axes[0].imshow(post_rgb)
        axes[0].set_title("Post-Event")
        axes[0].axis("off")

        im1 = axes[1].imshow(result["mean_prob"], cmap="RdYlGn_r", vmin=0, vmax=1)
        axes[1].set_title("Mean Probability")
        axes[1].axis("off")
        plt.colorbar(im1, ax=axes[1], fraction=0.046, pad=0.04)

        im2 = axes[2].imshow(result["std"], cmap="hot", vmin=0, vmax=0.3)
        axes[2].set_title("Model Uncertainty (Std)")
        axes[2].axis("off")
        plt.colorbar(im2, ax=axes[2], fraction=0.046, pad=0.04)

        # Reliable change: 0=no change (green), 1=change (red), 2=uncertain (yellow)
        cmap = matplotlib.colors.ListedColormap(["#2ecc71", "#e74c3c", "#f39c12"])
        axes[3].imshow(result["reliable_change"], cmap=cmap, vmin=0, vmax=2)
        axes[3].set_title("Reliable Prediction\n(Green=No Change, Red=Change, Yellow=Uncertain)")
        axes[3].axis("off")

        plt.tight_layout()
        import os
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        plt.savefig(save_path, dpi=100, bbox_inches="tight")
        plt.close()
        print(f"[MCDropout] Saved visualization: {save_path}")
