"""
gradcam.py
Grad-CAM implementation for the Siamese U-Net change detector.

Grad-CAM computes the gradient of the output with respect to the activations
of a target layer. The resulting heatmap highlights input regions that strongly
influence the model's prediction.

IMPORTANT CAVEAT (must be displayed in UI):
"Highlighted regions indicate image regions contributing strongly to the model
prediction. Grad-CAM is an attribution method, not a causal explanation."

Reference: Selvaraju et al., 2017. "Grad-CAM: Visual Explanations from Deep
Networks via Gradient-based Localization."
"""

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Optional, Tuple
import matplotlib.pyplot as plt
import matplotlib
matplotlib.use("Agg")  # non-interactive backend


class GradCAM:
    """
    Grad-CAM for the SiameseUNet model.

    Hooks into the bottleneck layer (deepest encoder features) to compute
    gradient-weighted class activation maps.

    Usage:
        gradcam = GradCAM(model, target_layer=model.encoder.bottleneck)
        cam = gradcam.compute(pre_tensor, post_tensor)
        overlay = gradcam.overlay(cam, post_image_rgb)
    """

    def __init__(self, model: nn.Module, target_layer: Optional[nn.Module] = None):
        self.model = model
        self.target_layer = target_layer or self._find_target_layer()
        self._activations = None
        self._gradients = None
        self._register_hooks()

    def _find_target_layer(self) -> nn.Module:
        """Auto-detect the bottleneck layer for hook registration."""
        # Try SiameseUNet bottleneck
        if hasattr(self.model, "encoder") and hasattr(self.model.encoder, "bottleneck"):
            return self.model.encoder.bottleneck[-1]  # Last conv in bottleneck
        # Fallback: last conv layer
        last_conv = None
        for module in self.model.modules():
            if isinstance(module, nn.Conv2d):
                last_conv = module
        if last_conv is None:
            raise ValueError("Could not find target layer for Grad-CAM")
        return last_conv

    def _register_hooks(self):
        """Register forward and backward hooks on the target layer."""
        def save_activation(module, input, output):
            self._activations = output.detach()

        def save_gradient(module, grad_input, grad_output):
            self._gradients = grad_output[0].detach()

        self.target_layer.register_forward_hook(save_activation)
        self.target_layer.register_full_backward_hook(save_gradient)

    def compute(
        self,
        pre: torch.Tensor,
        post: torch.Tensor,
        target_class: int = 1,
    ) -> np.ndarray:
        """
        Compute Grad-CAM heatmap.

        Args:
            pre: [1, C, H, W] pre-event image tensor
            post: [1, C, H, W] post-event image tensor
            target_class: 1 for change (default)

        Returns:
            cam: [H, W] heatmap in [0, 1], upsampled to input resolution
        """
        self.model.eval()
        pre = pre.requires_grad_(False)
        post = post.requires_grad_(False)

        # Forward pass
        logits = self.model(pre, post)  # [1, 1, H, W]

        # Aggregate output (mean of change pixels or global mean)
        score = logits.mean()

        # Backward
        self.model.zero_grad()
        score.backward()

        if self._gradients is None or self._activations is None:
            raise RuntimeError("Grad-CAM hooks did not fire. Check target layer.")

        # Global average pool gradients over spatial dims: [C]
        weights = self._gradients.mean(dim=(2, 3), keepdim=True)  # [1, C, 1, 1]

        # Weighted combination of activation maps
        cam = (weights * self._activations).sum(dim=1, keepdim=True)  # [1, 1, H, W]
        cam = F.relu(cam)

        # Upsample to input resolution
        h, w = pre.shape[2], pre.shape[3]
        cam = F.interpolate(cam, size=(h, w), mode="bilinear", align_corners=True)

        # Normalize to [0, 1]
        cam = cam.squeeze().cpu().numpy()
        cam_min, cam_max = cam.min(), cam.max()
        if cam_max - cam_min > 1e-8:
            cam = (cam - cam_min) / (cam_max - cam_min)
        else:
            cam = np.zeros_like(cam)

        return cam

    def overlay(
        self,
        cam: np.ndarray,
        image: np.ndarray,
        alpha: float = 0.5,
        colormap: str = "jet",
    ) -> np.ndarray:
        """
        Overlay Grad-CAM heatmap on the input image.

        Args:
            cam: [H, W] heatmap in [0, 1]
            image: [H, W, 3] RGB image normalized to [0, 1]
            alpha: Overlay transparency
            colormap: Matplotlib colormap name

        Returns:
            overlay: [H, W, 3] uint8 RGB image
        """
        cmap = plt.get_cmap(colormap)
        heatmap = cmap(cam)[:, :, :3]  # [H, W, 3] in [0, 1]

        image_clipped = np.clip(image, 0, 1)
        overlay = (1 - alpha) * image_clipped + alpha * heatmap
        overlay = np.clip(overlay, 0, 1)
        return (overlay * 255).astype(np.uint8)

    def save_visualization(
        self,
        pre_rgb: np.ndarray,
        post_rgb: np.ndarray,
        prediction: np.ndarray,
        cam: np.ndarray,
        save_path: str,
        title: str = "Grad-CAM Explanation",
    ):
        """
        Save a 4-panel Grad-CAM visualization figure.

        Args:
            pre_rgb: [H, W, 3] uint8 pre-event image
            post_rgb: [H, W, 3] uint8 post-event image
            prediction: [H, W] binary change prediction in {0, 1}
            cam: [H, W] Grad-CAM heatmap in [0, 1]
            save_path: Output file path (.png)
            title: Figure title
        """
        overlay = self.overlay(cam, post_rgb.astype(np.float32) / 255.0)

        fig, axes = plt.subplots(1, 4, figsize=(16, 4))
        fig.suptitle(title, fontsize=12)

        axes[0].imshow(pre_rgb)
        axes[0].set_title("Pre-Event")
        axes[0].axis("off")

        axes[1].imshow(post_rgb)
        axes[1].set_title("Post-Event")
        axes[1].axis("off")

        axes[2].imshow(prediction, cmap="RdYlGn_r", vmin=0, vmax=1)
        axes[2].set_title("Change Prediction")
        axes[2].axis("off")

        im = axes[3].imshow(cam, cmap="jet", vmin=0, vmax=1)
        axes[3].set_title("Grad-CAM")
        axes[3].axis("off")
        plt.colorbar(im, ax=axes[3], fraction=0.046, pad=0.04)

        plt.tight_layout()
        import os
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        plt.savefig(save_path, dpi=100, bbox_inches="tight")
        plt.close()
        print(f"[GradCAM] Saved visualization: {save_path}")
