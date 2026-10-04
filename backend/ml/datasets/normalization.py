"""
normalization.py
Computes and saves per-band normalization statistics from the TRAINING SPLIT ONLY.

Uses TorchGeo OSCD + train indices to ensure:
- No data leakage from val/test splits
- Consistent normalization across all experiments
- Welford's online algorithm to avoid loading all data into memory

Band note: TorchGeo OSCD returns values in raw Sentinel-2 DN (0-10000+ range).
We compute mean/std from actual training data rather than assuming fixed range.
"""
import os
import json
import numpy as np
from typing import List, Dict, Optional


# TorchGeo OSCD band order
OSCD_BANDS = ('B01', 'B02', 'B03', 'B04', 'B05', 'B06', 'B07', 'B08', 'B8A', 'B09', 'B10', 'B11', 'B12')
OSCD_BAND_INDEX = {name: i for i, name in enumerate(OSCD_BANDS)}


def compute_normalization_stats(
    data_root: str,
    bands: List[str],
    results_dir: str,
    train_indices: Optional[List[int]] = None,
    target_size: tuple = (256, 256),
) -> Dict:
    """
    Compute per-band mean and std on TRAINING SPLIT ONLY.

    Uses Welford's online algorithm to compute stats without loading all data.

    Args:
        data_root: Path to data/oscd100/
        bands: Band names to compute stats for (subset of OSCD_BANDS)
        results_dir: Where to save normalization.json
        train_indices: Indices of training cities (to exclude val)
        target_size: Image size for resampling consistency

    Returns:
        Dict with 'mean', 'std', 'min', 'max' per band
    """
    print("[Normalization] Computing stats on TRAINING SPLIT ONLY...")
    print(f"[Normalization] Bands: {bands}")

    from torchgeo.datasets import OSCD
    import torch
    import torch.nn.functional as F

    tg_ds = OSCD(root=data_root, split="train", download=False)
    indices = train_indices if train_indices is not None else list(range(len(tg_ds)))

    band_indices = [OSCD_BAND_INDEX[b] for b in bands]
    n_bands = len(bands)

    # Welford's algorithm
    count = np.zeros(n_bands, dtype=np.float64)
    mean = np.zeros(n_bands, dtype=np.float64)
    M2 = np.zeros(n_bands, dtype=np.float64)
    min_vals = np.full(n_bands, np.inf)
    max_vals = np.full(n_bands, -np.inf)

    for i, idx in enumerate(indices):
        sample = tg_ds[idx]
        img = sample.get("image", sample.get("images")).float()  # [2, 13, H, W]

        # Process both pre and post
        for t in range(img.shape[0]):
            frame = img[t]  # [13, H, W]
            # Select bands
            frame_sel = frame[band_indices]  # [n_bands, H, W]
            # Resize
            if frame_sel.shape[1:] != target_size:
                frame_sel = F.interpolate(
                    frame_sel.unsqueeze(0), size=target_size,
                    mode="bilinear", align_corners=False
                ).squeeze(0)

            for bi in range(n_bands):
                band_vals = frame_sel[bi].numpy().ravel()
                for x in band_vals:
                    count[bi] += 1
                    delta = x - mean[bi]
                    mean[bi] += delta / count[bi]
                    delta2 = x - mean[bi]
                    M2[bi] += delta * delta2
                min_vals[bi] = min(min_vals[bi], float(band_vals.min()))
                max_vals[bi] = max(max_vals[bi], float(band_vals.max()))

        if (i + 1) % 5 == 0 or i == 0:
            print(f"[Normalization] Processed {i+1}/{len(indices)} training cities...")

    std = np.sqrt(M2 / (count - 1))

    stats = {
        "bands": bands,
        "mean": mean.tolist(),
        "std": std.tolist(),
        "min": min_vals.tolist(),
        "max": max_vals.tolist(),
        "n_samples": len(indices),
        "computed_on": "train split only",
        "sentinel2_scale": "raw DN (0-10000+ range)",
    }

    os.makedirs(results_dir, exist_ok=True)
    out_path = os.path.join(results_dir, "normalization.json")
    with open(out_path, "w") as f:
        json.dump(stats, f, indent=2)

    print(f"[Normalization] Saved to {out_path}")
    print(f"[Normalization] Mean: {[f'{m:.1f}' for m in mean]}")
    print(f"[Normalization] Std:  {[f'{s:.1f}' for s in std]}")
    return stats


def load_normalization_stats(results_dir: str) -> Optional[Dict]:
    """Load pre-computed normalization stats."""
    path = os.path.join(results_dir, "normalization.json")
    if not os.path.exists(path):
        return None
    with open(path) as f:
        return json.load(f)
