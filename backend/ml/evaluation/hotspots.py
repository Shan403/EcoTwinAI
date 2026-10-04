"""
hotspots.py
Hotspot detection and priority scoring from change detection outputs.

Converts the predicted change map into connected components (spatial blobs),
computes per-hotspot statistics, and ranks by MODEL-DERIVED PRIORITY SCORE.

MODEL-DERIVED PRIORITY SCORE formula:
    priority = normalized_probability * normalized_area * reliability_factor

where:
    normalized_probability = mean change probability of hotspot pixels (scaled 0-1)
    normalized_area = area / max_area (relative size)
    reliability_factor = 1 - mean_uncertainty (lower uncertainty → higher reliability)

IMPORTANT: This is a model-derived score only, not an objectively optimal
ecological or conservation priority score. The formula is configurable.
"""
import numpy as np
import json
import os
from typing import List, Dict, Optional
from scipy import ndimage


# Sentinel-2 ground resolution (10m/pixel for B02, B03, B04, B08)
SENTINEL2_RESOLUTION_M = 10.0
M2_PER_HA = 10_000.0


def extract_hotspots(
    change_map: np.ndarray,
    mean_prob: np.ndarray,
    uncertainty: Optional[np.ndarray] = None,
    min_area_pixels: int = 10,
    resolution_m: float = SENTINEL2_RESOLUTION_M,
) -> List[Dict]:
    """
    Extract and characterize spatial change hotspots.

    Args:
        change_map: [H, W] binary change prediction {0, 1}
        mean_prob: [H, W] change probability map in [0, 1]
        uncertainty: [H, W] model uncertainty map (std from MC Dropout), optional
        min_area_pixels: Minimum hotspot size in pixels
        resolution_m: Ground sampling distance in meters (for area calculation)

    Returns:
        List of hotspot dicts, sorted by priority score (descending)
    """
    if uncertainty is None:
        uncertainty = np.zeros_like(mean_prob)

    # Connected components labeling
    labeled_array, n_components = ndimage.label(change_map)
    print(f"[Hotspots] Found {n_components} connected components")

    hotspots = []
    for label_id in range(1, n_components + 1):
        mask = labeled_array == label_id
        area_px = int(mask.sum())

        if area_px < min_area_pixels:
            continue

        prob_vals = mean_prob[mask]
        unc_vals = uncertainty[mask]

        mean_prob_hs = float(prob_vals.mean())
        max_prob_hs = float(prob_vals.max())
        mean_unc_hs = float(unc_vals.mean())

        # Physical area
        area_m2 = area_px * (resolution_m ** 2)
        area_ha = area_m2 / M2_PER_HA

        # Bounding box
        rows, cols = np.where(mask)
        bbox = {
            "row_min": int(rows.min()),
            "row_max": int(rows.max()),
            "col_min": int(cols.min()),
            "col_max": int(cols.max()),
        }
        centroid = {
            "row": float(rows.mean()),
            "col": float(cols.mean()),
        }

        hotspots.append({
            "id": label_id,
            "area_pixels": area_px,
            "area_m2": round(area_m2, 1),
            "area_ha": round(area_ha, 4),
            "mean_change_probability": round(mean_prob_hs, 4),
            "max_change_probability": round(max_prob_hs, 4),
            "mean_uncertainty": round(mean_unc_hs, 4),
            "reliability_factor": round(1.0 - mean_unc_hs, 4),
            "bbox": bbox,
            "centroid": centroid,
            "resolution_m": resolution_m,
        })

    # Compute priority scores
    hotspots = compute_priority_scores(hotspots)

    # Sort by priority descending
    hotspots = sorted(hotspots, key=lambda h: h["priority_score"], reverse=True)

    # Re-assign rank
    for rank, hs in enumerate(hotspots, start=1):
        hs["rank"] = rank

    print(f"[Hotspots] {len(hotspots)} hotspots (after min_area filter: {min_area_pixels}px)")
    return hotspots


def compute_priority_scores(hotspots: List[Dict]) -> List[Dict]:
    """
    Compute MODEL-DERIVED PRIORITY SCORE for each hotspot.

    Formula:
        priority = norm_prob * norm_area * reliability_factor

    Components:
        - norm_prob: mean change probability (already 0-1)
        - norm_area: area / max_area (relative size among all hotspots)
        - reliability_factor: 1 - mean_uncertainty

    This is a model-derived score only.
    """
    if not hotspots:
        return hotspots

    max_area = max(h["area_pixels"] for h in hotspots)
    if max_area == 0:
        max_area = 1

    for hs in hotspots:
        norm_prob = hs["mean_change_probability"]
        norm_area = hs["area_pixels"] / max_area
        reliability = hs["reliability_factor"]
        priority = norm_prob * norm_area * reliability
        hs["priority_score"] = round(float(priority), 4)
        hs["priority_components"] = {
            "norm_prob": round(norm_prob, 4),
            "norm_area": round(norm_area, 4),
            "reliability_factor": round(reliability, 4),
            "formula": "priority = norm_prob × norm_area × reliability_factor",
            "note": "MODEL-DERIVED PRIORITY SCORE — not an objectively optimal conservation score",
        }

    return hotspots


def post_process_predictions(
    change_map: np.ndarray,
    min_area_pixels: int = 5,
    n_dilate: int = 0,
) -> np.ndarray:
    """
    Optional conservative post-processing:
    - Remove small isolated predicted regions
    - Optional morphological dilation

    Args:
        change_map: [H, W] binary change prediction
        min_area_pixels: Minimum component size to keep
        n_dilate: Number of dilation iterations (0 = no dilation)

    Returns:
        Processed change map
    """
    # Remove small components
    labeled, n = ndimage.label(change_map)
    processed = np.zeros_like(change_map)
    for label_id in range(1, n + 1):
        mask = labeled == label_id
        if mask.sum() >= min_area_pixels:
            processed[mask] = 1

    # Optional dilation
    if n_dilate > 0:
        struct = ndimage.generate_binary_structure(2, 2)
        processed = ndimage.binary_dilation(processed, structure=struct, iterations=n_dilate).astype(np.uint8)

    return processed


def save_hotspots(hotspots: List[Dict], results_dir: str, filename: str = "hotspots.json"):
    """Save hotspot list to JSON."""
    os.makedirs(results_dir, exist_ok=True)
    path = os.path.join(results_dir, filename)
    with open(path, "w") as f:
        json.dump({
            "n_hotspots": len(hotspots),
            "hotspots": hotspots,
            "priority_formula": "priority = norm_prob × norm_area × reliability_factor",
            "note": "MODEL-DERIVED PRIORITY SCORE — not an objectively optimal conservation score",
        }, f, indent=2)
    print(f"[Hotspots] Saved {len(hotspots)} hotspots to {path}")
