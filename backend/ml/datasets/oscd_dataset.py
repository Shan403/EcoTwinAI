"""
oscd_dataset.py
PyTorch Dataset class wrapping TorchGeo's OSCD dataset.

Key facts about TorchGeo OSCD:
- split: 'train' (14 cities) or 'test' (10 cities)
- returns dict {'image': Tensor[2, C, H, W], 'mask': Tensor[1, H, W]}
  where image[0] = pre, image[1] = post
- mask values: 0=no change, 255=change
- all_bands: ('B01','B02','B03','B04','B05','B06','B07','B08','B8A','B09','B10','B11','B12')
- The OSCD dataset cities vary in spatial resolution (10m, 20m, 60m per band)
  TorchGeo resamples all bands to a common resolution

We wrap TorchGeo OSCD to:
1. Select specific bands (default: B02, B03, B04, B08 = RGB+NIR)
2. Normalize labels: 255 → 1
3. Apply dataset-level normalization
4. Apply paired augmentation during training
5. Handle the train/val index split
"""
import os
import json
import random
import numpy as np
import torch
from torch.utils.data import Dataset, Subset
from typing import List, Optional, Tuple, Dict, Sequence

# TorchGeo OSCD band ordering
OSCD_BANDS = ('B01', 'B02', 'B03', 'B04', 'B05', 'B06', 'B07', 'B08', 'B8A', 'B09', 'B10', 'B11', 'B12')
OSCD_BAND_INDEX = {name: i for i, name in enumerate(OSCD_BANDS)}

# Default band selection (RGB + NIR)
DEFAULT_BANDS = ["B02", "B03", "B04", "B08"]


class OSCDDataset(Dataset):
    """
    OSCD change detection dataset with band selection, normalization, and augmentation.

    Wraps TorchGeo's OSCD class.

    Args:
        data_root: Path to data/oscd100/ directory
        split: 'train', 'val', or 'test'
        bands: Band names to use (subset of OSCD_BANDS)
        augment: Whether to apply training augmentation (train only)
        norm_stats: Pre-computed normalization statistics dict
        indices: Optional list of indices to use (for train/val split)
        target_size: Optional (H, W) to resize images
    """

    def __init__(
        self,
        data_root: str,
        split: str = "train",
        bands: List[str] = None,
        augment: bool = False,
        norm_stats: Optional[Dict] = None,
        indices: Optional[List[int]] = None,
        target_size: Optional[Tuple[int, int]] = (256, 256),
    ):
        assert split in ["train", "val", "test"], f"Invalid split: {split}"
        self.data_root = data_root
        self.split = split
        self.bands = bands or DEFAULT_BANDS
        self.band_indices = [OSCD_BAND_INDEX[b] for b in self.bands]
        self.augment = augment
        self.norm_stats = norm_stats
        self.indices = indices
        self.target_size = target_size

        # Load TorchGeo dataset
        from torchgeo.datasets import OSCD
        # val uses the train split from TorchGeo, then we subset by indices
        tg_split = "train" if split in ["train", "val"] else "test"
        self._tg_ds = OSCD(root=data_root, split=tg_split, download=False)

        # Apply index subset
        if indices is not None:
            self._indices = indices
        else:
            self._indices = list(range(len(self._tg_ds)))

        print(f"[OSCDDataset] Split='{split}', samples={len(self._indices)}, bands={self.bands}, augment={augment}")

    def __len__(self) -> int:
        return len(self._indices)

    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        tg_idx = self._indices[idx]
        sample = self._tg_ds[tg_idx]

        # TorchGeo returns {'image': [2, C, H, W], 'mask': [1, H, W]}
        # Some versions may differ — handle both
        img = sample.get("image", sample.get("images"))  # [2, C, H, W]
        mask = sample.get("mask", sample.get("label"))   # [1, H, W] or [H, W]

        if img is None:
            raise KeyError(f"Cannot find image key in sample. Keys: {list(sample.keys())}")

        # Ensure float32
        img = img.float()  # [2, C, H, W]
        mask = mask.float()  # [1, H, W] or [H, W]

        # Normalize mask: if max > 1 (e.g. 255), scale to 1, else keep binary 0/1
        if mask.max() > 1.0:
            mask = (mask / 255.0).clamp(0, 1)
        else:
            mask = (mask > 0.5).float()
        if mask.ndim == 2:
            mask = mask.unsqueeze(0)  # [1, H, W]

        # Extract pre and post
        if img.ndim == 4:
            pre = img[0]   # [C, H, W]
            post = img[1]  # [C, H, W]
        elif img.ndim == 3:
            # Single image — should not happen but handle gracefully
            pre = img
            post = img
        else:
            raise ValueError(f"Unexpected image shape: {img.shape}")

        # Select bands
        pre = pre[self.band_indices]    # [n_bands, H, W]
        post = post[self.band_indices]  # [n_bands, H, W]

        # Resize to target size if needed
        if self.target_size is not None:
            h, w = pre.shape[1], pre.shape[2]
            if (h, w) != self.target_size:
                import torch.nn.functional as F
                pre = F.interpolate(pre.unsqueeze(0), size=self.target_size, mode="bilinear", align_corners=False).squeeze(0)
                post = F.interpolate(post.unsqueeze(0), size=self.target_size, mode="bilinear", align_corners=False).squeeze(0)
                mask = F.interpolate(mask.unsqueeze(0), size=self.target_size, mode="nearest").squeeze(0)

        # Normalize
        if self.norm_stats is not None:
            mean = torch.tensor(self.norm_stats["mean"], dtype=torch.float32).view(-1, 1, 1)
            std = torch.tensor(self.norm_stats["std"], dtype=torch.float32).view(-1, 1, 1)
            pre = (pre - mean) / (std + 1e-6)
            post = (post - mean) / (std + 1e-6)
        else:
            # Simple scaling: Sentinel-2 values are typically 0-10000
            pre = pre / 10000.0
            post = post / 10000.0

        # Paired augmentation (training only)
        if self.augment:
            pre, post, mask = self._paired_augment(pre, post, mask)

        return {
            "pre": pre,           # [C, H, W]
            "post": post,         # [C, H, W]
            "label": mask,        # [1, H, W] in {0, 1}
            "sample_id": f"{self.split}_{idx}",
        }

    def _paired_augment(
        self,
        pre: torch.Tensor,
        post: torch.Tensor,
        label: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        Apply identical geometric transformation to pre, post, and label.
        CRITICAL: Same transform on all three to prevent data leakage.
        """
        # Horizontal flip
        if random.random() > 0.5:
            pre = torch.flip(pre, dims=[2])
            post = torch.flip(post, dims=[2])
            label = torch.flip(label, dims=[2])

        # Vertical flip
        if random.random() > 0.5:
            pre = torch.flip(pre, dims=[1])
            post = torch.flip(post, dims=[1])
            label = torch.flip(label, dims=[1])

        # Random 90-degree rotation (0, 90, 180, 270)
        k = random.randint(0, 3)
        if k > 0:
            pre = torch.rot90(pre, k=k, dims=[1, 2])
            post = torch.rot90(post, k=k, dims=[1, 2])
            label = torch.rot90(label, k=k, dims=[1, 2])

        # Mild radiometric/spectral jitter (teaches model to ignore inter-pass atmospheric/sensor variance)
        if random.random() > 0.4:
            scale_pre = 1.0 + (random.random() - 0.5) * 0.12  # +/- 6%
            pre = pre * scale_pre
        if random.random() > 0.4:
            scale_post = 1.0 + (random.random() - 0.5) * 0.12  # +/- 6%
            post = post * scale_post

        return pre, post, label

    def get_sample_info(self, idx: int) -> Dict:
        return {"index": idx, "tg_index": self._indices[idx], "split": self.split}


def load_split_indices(results_dir: str):
    """Load pre-computed train/val split indices."""
    path = os.path.join(results_dir, "split_info.json")
    if os.path.exists(path):
        with open(path) as f:
            info = json.load(f)
        return info["train_indices"], info["val_indices"]
    return None, None


def create_datasets(
    data_root: str,
    results_dir: str,
    bands: List[str] = None,
    norm_stats: Optional[Dict] = None,
    target_size: Tuple[int, int] = (256, 256),
) -> Tuple[OSCDDataset, OSCDDataset, OSCDDataset]:
    """
    Factory function to create train/val/test datasets.
    Loads split indices from results_dir/split_info.json.
    """
    train_indices, val_indices = load_split_indices(results_dir)
    if train_indices is None:
        raise FileNotFoundError(f"split_info.json not found in {results_dir}. Run setup_dataset.py first.")

    train_ds = OSCDDataset(data_root, "train", bands=bands, augment=True,
                           norm_stats=norm_stats, indices=train_indices, target_size=target_size)
    val_ds = OSCDDataset(data_root, "val", bands=bands, augment=False,
                         norm_stats=norm_stats, indices=val_indices, target_size=target_size)
    test_ds = OSCDDataset(data_root, "test", bands=bands, augment=False,
                          norm_stats=norm_stats, indices=None, target_size=target_size)
    return train_ds, val_ds, test_ds
