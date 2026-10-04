"""
upload_inference_service.py
Handles user-uploaded GeoTIFF imagery end-to-end.

Pipeline:
  1. Read GeoTIFF (before + after)
  2. Validate (file, bands, dimensions, spatial metadata)
  3. Extract required bands (B02/B03/B04/B08)
  4. Normalize using frozen training statistics
  5. Tile 256×256 with overlap if image > 256×256
  6. Run inference on each tile
  7. Reconstruct full-resolution prediction map
  8. Return numpy arrays for all outputs

IMPORTANT:
- Normalization stats are loaded from experiments/results/normalization.json
- They are NEVER recalculated from the user's image
- Band extraction supports 4-band and 13-band Sentinel-2 GeoTIFFs
- Tiling uses Hann-window blending in overlap regions
"""
import os
import sys
import json
import tempfile
import logging
import numpy as np
from typing import Dict, List, Optional, Tuple, Any
from pathlib import Path

PROJECT_ROOT = os.path.abspath(
    os.path.join(os.path.dirname(__file__), "..", "..", "..")
)
sys.path.insert(0, os.path.join(PROJECT_ROOT, "backend"))
sys.path.insert(0, PROJECT_ROOT)

logger = logging.getLogger(__name__)

# ── Constants ────────────────────────────────────────────────────────────────

# TorchGeo / standard OSCD Sentinel-2 13-band order
SENTINEL2_13_BAND_NAMES = (
    "B01", "B02", "B03", "B04", "B05", "B06",
    "B07", "B08", "B8A", "B09", "B10", "B11", "B12",
)
SENTINEL2_13_BAND_INDEX: Dict[str, int] = {
    name: i for i, name in enumerate(SENTINEL2_13_BAND_NAMES)
}

# Required model bands
REQUIRED_BANDS = ["B02", "B03", "B04", "B08"]
REQUIRED_BAND_INDICES_IN_13 = [
    SENTINEL2_13_BAND_INDEX[b] for b in REQUIRED_BANDS
]  # [1, 2, 3, 7]

# Limits
MAX_FILE_BYTES = 500 * 1024 * 1024   # 500 MB
MAX_PIXELS_DIM = 10_000               # 10k × 10k

# Tile parameters
TILE_SIZE = 256
DEFAULT_OVERLAP = 32

RESULTS_DIR = os.path.join(PROJECT_ROOT, "experiments", "results")
NORM_PATH = os.path.join(RESULTS_DIR, "normalization.json")


# ── Error codes ──────────────────────────────────────────────────────────────

class UploadError(Exception):
    """Structured upload/validation error."""
    def __init__(self, error_code: str, message: str):
        self.error_code = error_code
        self.message = message
        super().__init__(message)


# ── Normalization ────────────────────────────────────────────────────────────

def _load_norm_stats() -> Dict:
    """Load frozen training normalization stats. Raises if missing."""
    if not os.path.exists(NORM_PATH):
        raise UploadError(
            "NORMALIZATION_MISSING",
            "Model normalization parameters not found. Please complete model training first.",
        )
    with open(NORM_PATH) as f:
        return json.load(f)


def normalize_bands(arr: np.ndarray, norm_stats: Dict) -> np.ndarray:
    """
    Normalize a [C, H, W] array using frozen training mean/std.

    Args:
        arr: [C, H, W] float32 band array
        norm_stats: dict with 'mean' and 'std' lists (one per band)

    Returns:
        [C, H, W] normalized float32 array
    """
    mean = np.array(norm_stats["mean"], dtype=np.float32).reshape(-1, 1, 1)
    std = np.array(norm_stats["std"], dtype=np.float32).reshape(-1, 1, 1)
    std = np.where(std < 1e-6, 1.0, std)
    return (arr - mean) / std


# ── GeoTIFF reading ──────────────────────────────────────────────────────────

def read_geotiff(path: str) -> Tuple[np.ndarray, Dict]:
    """
    Read a GeoTIFF file.

    Returns:
        arr: [bands, H, W] float32 array
        meta: dict with 'crs', 'transform', 'width', 'height', 'count',
              'nodata', 'band_descriptions'
    """
    try:
        import rasterio
    except ImportError:
        raise UploadError("DEPENDENCY_MISSING", "rasterio is required for GeoTIFF reading.")

    try:
        with rasterio.open(path) as src:
            arr = src.read().astype(np.float32)  # [bands, H, W]
            meta = {
                "crs": str(src.crs) if src.crs else None,
                "transform": list(src.transform)[:6] if src.transform else None,
                "width": src.width,
                "height": src.height,
                "count": src.count,
                "nodata": src.nodata,
                "band_descriptions": list(src.descriptions),
                "dtype": str(src.dtypes[0]),
                "driver": src.driver,
            }
    except Exception as e:
        raise UploadError(
            "READ_ERROR",
            f"Cannot read the uploaded file as a GeoTIFF. "
            f"Please upload a valid Sentinel-2 GeoTIFF. (Detail: {type(e).__name__})",
        )

    # Replace nodata with NaN
    if meta["nodata"] is not None:
        arr[arr == meta["nodata"]] = np.nan

    return arr, meta


# ── Band extraction ──────────────────────────────────────────────────────────

def detect_and_extract_bands(
    arr: np.ndarray,
    meta: Dict,
    required_bands: List[str] = REQUIRED_BANDS,
) -> Tuple[np.ndarray, Dict]:
    """
    Extract required bands from an uploaded GeoTIFF.

    Supports:
      - 4-band: assumes B02/B03/B04/B08 order → take bands 0-3 directly
      - 13-band: uses OSCD Sentinel-2 order → extract by index
      - Metadata-named bands: if band_descriptions contain band names

    Args:
        arr: [C, H, W] float32 array
        meta: metadata dict from read_geotiff
        required_bands: list of band names to extract

    Returns:
        extracted: [len(required_bands), H, W] float32
        band_info: dict describing what was detected/extracted
    """
    n_bands = arr.shape[0]
    descriptions = [d for d in meta.get("band_descriptions", []) if d]

    band_info = {
        "n_input_bands": n_bands,
        "required_bands": required_bands,
        "detection_method": None,
    }

    # Method 1: Named bands in metadata
    if descriptions:
        upper_desc = [d.upper().strip() for d in descriptions]
        indices = []
        for band in required_bands:
            found = None
            for i, desc in enumerate(upper_desc):
                if band.upper() in desc:
                    found = i
                    break
            if found is None:
                break
            indices.append(found)
        else:
            # All found in metadata
            extracted = arr[indices]  # [4, H, W]
            band_info["detection_method"] = "band_descriptions_metadata"
            band_info["detected_indices"] = indices
            logger.info(f"[UploadService] Bands extracted from metadata: {indices}")
            return extracted, band_info

    # Method 2: 4-band → assume B02/B03/B04/B08
    if n_bands == 4:
        extracted = arr  # use all 4 bands as-is
        band_info["detection_method"] = "4band_assumed_B02_B03_B04_B08"
        band_info["assumption"] = "4-band GeoTIFF: bands assumed to be B02/B03/B04/B08 in order"
        logger.info(f"[UploadService] 4-band GeoTIFF: assuming B02/B03/B04/B08")
        return extracted, band_info

    # Method 3: 13-band → OSCD standard order
    if n_bands == 13:
        indices = [SENTINEL2_13_BAND_INDEX[b] for b in required_bands]
        extracted = arr[indices]  # [4, H, W]
        band_info["detection_method"] = "13band_oscd_order"
        band_info["extracted_from_indices"] = indices
        logger.info(f"[UploadService] 13-band GeoTIFF: extracting indices {indices}")
        return extracted, band_info

    # Method 4: >= 4 bands but not 4 or 13
    if n_bands >= 4:
        # Best-effort: take first 4 bands
        extracted = arr[:4]
        band_info["detection_method"] = "first4_fallback"
        band_info["warning"] = (
            f"GeoTIFF has {n_bands} bands. "
            "Using first 4 bands (assumed B02/B03/B04/B08). "
            "For reliable results, use 4-band or 13-band Sentinel-2 GeoTIFFs."
        )
        logger.warning(f"[UploadService] {n_bands}-band file: using first 4 as fallback")
        return extracted, band_info

    # Method 5: 3 bands (e.g. standard RGB GeoTIFF)
    if n_bands == 3:
        # B02 (Blue), B03 (Green), B04 (Red) -> pad with Red band as NIR surrogate
        extracted = np.concatenate([arr, arr[2:3]], axis=0)  # [4, H, W]
        band_info["detection_method"] = "3band_rgb_padded"
        band_info["warning"] = (
            "3-band RGB image uploaded. Padded to 4 channels for exploratory analysis. "
            "For optimal accuracy, upload 4-band Sentinel-2 (B02, B03, B04, B08) GeoTIFFs."
        )
        logger.warning(f"[UploadService] 3-band RGB file: padded to 4 channels")
        return extracted, band_info

    # Unsupported band count (< 3)
    raise UploadError(
        "INSUFFICIENT_BANDS",
        f"The uploaded image has {n_bands} band(s). "
        "At least 3 bands (RGB) or 4 bands (Sentinel-2 B02, B03, B04, B08) are required.",
    )


# ── Validation ────────────────────────────────────────────────────────────────

def validate_file(path: str, label: str = "image") -> Dict:
    """Check file existence, size, extension."""
    checks = {}

    # Existence
    if not os.path.exists(path):
        raise UploadError("FILE_MISSING", f"{label} file not found after upload.")

    # Size
    size_bytes = os.path.getsize(path)
    checks["file_size_bytes"] = size_bytes
    if size_bytes > MAX_FILE_BYTES:
        raise UploadError(
            "FILE_TOO_LARGE",
            f"The uploaded {label} is too large ({size_bytes / 1e6:.0f} MB). "
            f"Maximum allowed: {MAX_FILE_BYTES / 1e6:.0f} MB.",
        )

    # Extension
    ext = Path(path).suffix.lower()
    if ext not in (".tif", ".tiff"):
        raise UploadError(
            "INVALID_FORMAT",
            f"Unsupported file format '{ext}'. "
            "Please upload a GeoTIFF file (.tif or .tiff).",
        )

    checks["file_size_mb"] = round(size_bytes / 1e6, 2)
    return checks


def validate_array(arr: np.ndarray, meta: Dict, label: str = "image") -> Dict:
    """Validate array contents and dimensions."""
    checks = {}
    c, h, w = arr.shape
    checks["shape"] = [c, h, w]

    # Dimension limits
    if h > MAX_PIXELS_DIM or w > MAX_PIXELS_DIM:
        raise UploadError(
            "IMAGE_TOO_LARGE",
            f"The uploaded {label} is too large ({h}×{w} pixels). "
            f"Maximum: {MAX_PIXELS_DIM}×{MAX_PIXELS_DIM} pixels per dimension. "
            "Please provide a smaller study area.",
        )

    # NaN / Inf check
    nan_count = int(np.isnan(arr).sum())
    inf_count = int(np.isinf(arr).sum())
    total = arr.size
    nan_pct = nan_count / total * 100 if total > 0 else 0.0
    checks["nan_pixels"] = nan_count
    checks["nan_pct"] = round(nan_pct, 3)
    checks["inf_pixels"] = inf_count

    if nan_pct > 50:
        raise UploadError(
            "EXCESSIVE_NODATA",
            f"The uploaded {label} contains {nan_pct:.1f}% missing values. "
            "The image may be corrupted or mostly empty.",
        )

    # Value range sanity
    valid = arr[~np.isnan(arr) & ~np.isinf(arr)]
    if valid.size > 0:
        checks["value_min"] = float(valid.min())
        checks["value_max"] = float(valid.max())
        checks["value_mean"] = float(valid.mean())

        # Warn if all zeros
        if valid.max() == 0:
            checks["warning_all_zeros"] = True

    return checks


def validate_compatibility(
    before_meta: Dict,
    after_meta: Dict,
    before_arr: np.ndarray,
    after_arr: np.ndarray,
) -> Dict:
    """Check that before and after images are spatially compatible."""
    checks = {}

    # Dimension compatibility
    bh, bw = before_arr.shape[1], before_arr.shape[2]
    ah, aw = after_arr.shape[1], after_arr.shape[2]
    if bh != ah or bw != aw:
        raise UploadError(
            "DIMENSION_MISMATCH",
            f"Before and after images have different spatial dimensions: "
            f"before is {bh}×{bw}, after is {ah}×{aw}. "
            "Please upload matching before/after images with the same spatial dimensions.",
        )
    checks["dimensions_compatible"] = True
    checks["shape"] = [bh, bw]

    # CRS compatibility warning
    before_crs = before_meta.get("crs")
    after_crs = after_meta.get("crs")
    if before_crs and after_crs and before_crs != after_crs:
        checks["crs_warning"] = (
            f"Before image CRS ({before_crs}) differs from after image CRS ({after_crs}). "
            "Results may be misaligned. For best results, use imagery in the same CRS."
        )
    elif before_crs:
        checks["crs"] = before_crs

    # Geotransform check
    bt = before_meta.get("transform")
    at = after_meta.get("transform")
    if bt and at:
        # Check resolution (indices 0 and 4 are pixel width and height)
        if abs(bt[0] - at[0]) > 1e-6 or abs(bt[4] - at[4]) > 1e-6:
            checks["resolution_warning"] = (
                "Before and after images appear to have different spatial resolutions. "
                "Results may be unreliable."
            )

    return checks


def run_validation(before_path: str, after_path: str) -> Dict:
    """
    Full validation pipeline for a before/after image pair.

    Returns:
        result dict with 'valid', 'checks', 'warnings', 'errors'
    """
    result = {
        "valid": False,
        "before": {},
        "after": {},
        "compatibility": {},
        "band_info": {},
        "warnings": [],
        "errors": [],
    }

    try:
        # File-level checks
        result["before"]["file"] = validate_file(before_path, "before image")
        result["after"]["file"] = validate_file(after_path, "after image")

        # Read
        before_arr, before_meta = read_geotiff(before_path)
        after_arr, after_meta = read_geotiff(after_path)

        # Array-level checks
        result["before"]["array"] = validate_array(before_arr, before_meta, "before image")
        result["after"]["array"] = validate_array(after_arr, after_meta, "after image")
        result["before"]["meta"] = {
            "crs": before_meta.get("crs"),
            "width": before_meta.get("width"),
            "height": before_meta.get("height"),
            "n_bands": before_meta.get("count"),
        }
        result["after"]["meta"] = {
            "crs": after_meta.get("crs"),
            "width": after_meta.get("width"),
            "height": after_meta.get("height"),
            "n_bands": after_meta.get("count"),
        }

        # Band extraction check (before)
        try:
            _, band_info_b = detect_and_extract_bands(before_arr, before_meta)
            result["band_info"]["before"] = band_info_b
            if "warning" in band_info_b:
                result["warnings"].append(band_info_b["warning"])
        except UploadError as e:
            raise UploadError("BAND_ERROR_BEFORE", f"Before image: {e.message}")

        # Band extraction check (after)
        try:
            _, band_info_a = detect_and_extract_bands(after_arr, after_meta)
            result["band_info"]["after"] = band_info_a
            if "warning" in band_info_a:
                result["warnings"].append(band_info_a["warning"])
        except UploadError as e:
            raise UploadError("BAND_ERROR_AFTER", f"After image: {e.message}")

        # Compatibility
        compat = validate_compatibility(before_meta, after_meta, before_arr, after_arr)
        result["compatibility"] = compat
        if "crs_warning" in compat:
            result["warnings"].append(compat["crs_warning"])
        if "resolution_warning" in compat:
            result["warnings"].append(compat["resolution_warning"])

        # NaN warnings
        for side in ("before", "after"):
            arr_checks = result[side]["array"]
            if arr_checks.get("nan_pct", 0) > 0:
                result["warnings"].append(
                    f"{side.capitalize()} image: {arr_checks['nan_pct']:.2f}% missing values (nodata)."
                )

        result["valid"] = True

    except UploadError as e:
        result["errors"].append({"code": e.error_code, "message": e.message})
        result["valid"] = False

    return result


# ── Tiling ────────────────────────────────────────────────────────────────────

def tile_array(
    arr: np.ndarray,
    tile_size: int = TILE_SIZE,
    overlap: int = DEFAULT_OVERLAP,
) -> Tuple[List[Dict], Tuple[int, int]]:
    """
    Tile a [C, H, W] array into overlapping 256×256 patches.

    Returns:
        tiles: list of dicts with 'pre_row', 'pre_col', 'data' (always tile_size×tile_size)
        padded_shape: (H_padded, W_padded)
    """
    c, h, w = arr.shape
    stride = tile_size - overlap

    # Pad to make divisible
    pad_h = max(0, ((h - tile_size + stride - 1) // stride) * stride + tile_size - h) if h > tile_size else max(0, tile_size - h)
    pad_w = max(0, ((w - tile_size + stride - 1) // stride) * stride + tile_size - w) if w > tile_size else max(0, tile_size - w)

    if pad_h > 0 or pad_w > 0:
        arr_padded = np.pad(arr, ((0, 0), (0, pad_h), (0, pad_w)), mode="reflect")
    else:
        arr_padded = arr

    H_pad = arr_padded.shape[1]
    W_pad = arr_padded.shape[2]

    tiles = []
    row_starts = list(range(0, H_pad - tile_size + 1, stride))
    col_starts = list(range(0, W_pad - tile_size + 1, stride))

    if not row_starts or row_starts[-1] + tile_size < H_pad:
        row_starts.append(H_pad - tile_size)
    if not col_starts or col_starts[-1] + tile_size < W_pad:
        col_starts.append(W_pad - tile_size)

    for r in row_starts:
        for c_start in col_starts:
            patch = arr_padded[:, r:r + tile_size, c_start:c_start + tile_size]
            tiles.append({"row": r, "col": c_start, "data": patch})

    return tiles, (H_pad, W_pad)


def reconstruct_from_tiles(
    tile_preds: List[Tuple[Dict, np.ndarray]],
    original_shape: Tuple[int, int],
    padded_shape: Tuple[int, int],
    tile_size: int = TILE_SIZE,
    overlap: int = DEFAULT_OVERLAP,
) -> np.ndarray:
    """
    Reconstruct full prediction map from tile predictions using Hann-window blending.

    Args:
        tile_preds: list of (tile_info, pred_array) where pred_array is [H_tile, W_tile]
        original_shape: (H_orig, W_orig)
        padded_shape: (H_padded, W_padded)

    Returns:
        [H_orig, W_orig] float32 prediction map
    """
    H_pad, W_pad = padded_shape
    H_orig, W_orig = original_shape

    # Hann window for smooth blending
    hann = np.hanning(tile_size + 2)[1:-1].astype(np.float32)
    hann_2d = np.outer(hann, hann)

    accum = np.zeros((H_pad, W_pad), dtype=np.float32)
    weights = np.zeros((H_pad, W_pad), dtype=np.float32)

    for tile_info, pred in tile_preds:
        r = tile_info["row"]
        c = tile_info["col"]
        pred_resized = pred[:tile_size, :tile_size] if pred.shape[0] >= tile_size else pred
        # Resize pred to tile_size if needed
        if pred_resized.shape != (tile_size, tile_size):
            from PIL import Image
            pil = Image.fromarray((np.clip(pred_resized, 0, 1) * 255).astype(np.uint8))
            pil = pil.resize((tile_size, tile_size), Image.BILINEAR)
            pred_resized = np.array(pil).astype(np.float32) / 255.0

        h_slice = slice(r, r + tile_size)
        w_slice = slice(c, c + tile_size)
        accum[h_slice, w_slice] += pred_resized * hann_2d
        weights[h_slice, w_slice] += hann_2d

    weights = np.where(weights < 1e-8, 1.0, weights)
    result = accum / weights

    # Crop back to original size
    return result[:H_orig, :W_orig]


# ── Full inference pipeline ──────────────────────────────────────────────────

def preprocess_for_inference(
    arr: np.ndarray,
    meta: Dict,
    norm_stats: Dict,
) -> np.ndarray:
    """
    Extract required bands and normalize. Returns [4, H, W] float32.
    """
    # Replace inf values
    arr = np.where(np.isinf(arr), np.nan, arr)

    # Extract bands
    extracted, band_info = detect_and_extract_bands(arr, meta)

    # Replace NaN with band median (safe imputation)
    for i in range(extracted.shape[0]):
        band = extracted[i]
        nan_mask = np.isnan(band)
        if nan_mask.any():
            median_val = float(np.nanmedian(band))
            extracted[i][nan_mask] = median_val

    # Normalize with frozen training stats
    normalized = normalize_bands(extracted, norm_stats)

    return normalized, band_info


def run_tiled_inference(
    model_service,
    before_norm: np.ndarray,
    after_norm: np.ndarray,
    tile_size: int = TILE_SIZE,
    overlap: int = DEFAULT_OVERLAP,
) -> np.ndarray:
    """
    Run model inference with tiling. Returns full-resolution [H, W] probability map.

    Args:
        model_service: ModelService instance with loaded model
        before_norm: [4, H, W] normalized before image
        after_norm: [4, H, W] normalized after image

    Returns:
        [H, W] float32 probability map in [0, 1]
    """
    import torch

    _, H, W = before_norm.shape
    original_shape = (H, W)

    # Tile both images
    before_tiles, padded_shape = tile_array(before_norm, tile_size, overlap)
    after_tiles, _ = tile_array(after_norm, tile_size, overlap)

    assert len(before_tiles) == len(after_tiles), "Tile count mismatch"

    device = model_service.device
    model_service.model.eval()

    tile_preds = []
    with torch.no_grad():
        for b_tile, a_tile in zip(before_tiles, after_tiles):
            pre_t = torch.from_numpy(b_tile["data"]).unsqueeze(0).to(device)   # [1, 4, 256, 256]
            post_t = torch.from_numpy(a_tile["data"]).unsqueeze(0).to(device)  # [1, 4, 256, 256]
            logits = model_service.model(pre_t, post_t)                        # [1, 1, 256, 256]
            prob = torch.sigmoid(logits)[0, 0].cpu().numpy()                   # [256, 256]
            tile_preds.append((b_tile, prob))

    # Reconstruct
    prob_map = reconstruct_from_tiles(
        tile_preds, original_shape, padded_shape, tile_size, overlap
    )
    return prob_map


def run_tiled_mc_dropout(
    model_service,
    before_norm: np.ndarray,
    after_norm: np.ndarray,
    n_passes: int = 20,
    tile_size: int = TILE_SIZE,
    overlap: int = DEFAULT_OVERLAP,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Run MC Dropout tiled inference. Returns (mean_prob, std) full-resolution maps.
    """
    import torch

    _, H, W = before_norm.shape
    original_shape = (H, W)

    before_tiles, padded_shape = tile_array(before_norm, tile_size, overlap)
    after_tiles, _ = tile_array(after_norm, tile_size, overlap)

    model = model_service.model
    device = model_service.device

    # Enable MC Dropout
    model.eval()
    if hasattr(model, "enable_mc_dropout"):
        model.enable_mc_dropout()
    else:
        import torch.nn as nn
        for m in model.modules():
            if isinstance(m, (nn.Dropout, nn.Dropout2d)):
                m.train()

    mean_tiles = []
    std_tiles = []

    with torch.no_grad():
        for b_tile, a_tile in zip(before_tiles, after_tiles):
            pre_t = torch.from_numpy(b_tile["data"]).unsqueeze(0).to(device)
            post_t = torch.from_numpy(a_tile["data"]).unsqueeze(0).to(device)

            pass_probs = []
            for _ in range(n_passes):
                logits = model(pre_t, post_t)
                prob = torch.sigmoid(logits)[0, 0].cpu().numpy()
                pass_probs.append(prob)

            all_probs = np.stack(pass_probs, axis=0)  # [n_passes, H, W]
            mean_tiles.append((b_tile, all_probs.mean(axis=0)))
            std_tiles.append((b_tile, all_probs.std(axis=0)))

    model.eval()  # Restore eval mode

    mean_map = reconstruct_from_tiles(mean_tiles, original_shape, padded_shape, tile_size, overlap)
    std_map = reconstruct_from_tiles(std_tiles, original_shape, padded_shape, tile_size, overlap)
    return mean_map, std_map


def arrays_to_png_base64(arr: np.ndarray, colormap: str = "viridis") -> str:
    """Convert a [H, W] float array to a base64-encoded PNG string."""
    import base64
    import io
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from PIL import Image

    arr_clipped = np.clip(arr, 0, 1)
    cmap = plt.get_cmap(colormap)
    rgba = (cmap(arr_clipped) * 255).astype(np.uint8)
    img = Image.fromarray(rgba[:, :, :3], "RGB")
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    buf.seek(0)
    return base64.b64encode(buf.read()).decode("utf-8")


def map_to_list_downsampled(arr: np.ndarray, max_dim: int = 256) -> list:
    """Downsample a 2D array and return as nested list for JSON transport."""
    h, w = arr.shape
    if h > max_dim or w > max_dim:
        from PIL import Image
        scale = max(h, w) / max_dim
        new_h = max(1, int(h / scale))
        new_w = max(1, int(w / scale))
        pil = Image.fromarray((np.clip(arr, 0, 1) * 255).astype(np.uint8))
        pil = pil.resize((new_w, new_h), Image.BILINEAR)
        arr = np.array(pil).astype(np.float32) / 255.0
    return arr.tolist()


def map_to_list_binary_downsampled(arr: np.ndarray, max_dim: int = 256) -> list:
    """Downsample a binary [H, W] array and return as nested list."""
    h, w = arr.shape
    if h > max_dim or w > max_dim:
        from PIL import Image
        scale = max(h, w) / max_dim
        new_h = max(1, int(h / scale))
        new_w = max(1, int(w / scale))
        pil = Image.fromarray((arr * 255).astype(np.uint8))
        pil = pil.resize((new_w, new_h), Image.NEAREST)
        arr = (np.array(pil) > 127).astype(np.uint8)
    return arr.tolist()


def run_full_upload_pipeline(
    before_path: str,
    after_path: str,
    model_service,
    n_mc_passes: int = 20,
    uncertainty_threshold: float = 0.1,
    tile_size: int = TILE_SIZE,
    overlap: int = DEFAULT_OVERLAP,
) -> Dict[str, Any]:
    """
    Full upload pipeline: read → validate → preprocess → inference → all outputs.

    Args:
        before_path: path to before GeoTIFF
        after_path: path to after GeoTIFF
        model_service: loaded ModelService instance
        n_mc_passes: number of MC Dropout passes
        uncertainty_threshold: std above which a pixel is 'uncertain'

    Returns:
        dict with all output arrays and metadata
    """
    import torch

    logger.info("[UploadPipeline] Starting full pipeline")

    # Load norm stats
    norm_stats = _load_norm_stats()
    threshold = model_service.threshold

    # Read files
    before_arr, before_meta = read_geotiff(before_path)
    after_arr, after_meta = read_geotiff(after_path)
    H, W = before_arr.shape[1], before_arr.shape[2]
    logger.info(f"[UploadPipeline] Image shape: {H}×{W}, before bands: {before_arr.shape[0]}, after bands: {after_arr.shape[0]}")

    # Preprocess
    before_norm, before_band_info = preprocess_for_inference(before_arr, before_meta, norm_stats)
    after_norm, after_band_info = preprocess_for_inference(after_arr, after_meta, norm_stats)

    # Tiled inference
    logger.info(f"[UploadPipeline] Running tiled inference (tile={tile_size}, overlap={overlap})")
    prob_map = run_tiled_inference(model_service, before_norm, after_norm, tile_size, overlap)
    change_map = (prob_map >= threshold).astype(np.uint8)

    # MC Dropout uncertainty
    logger.info(f"[UploadPipeline] Running MC Dropout ({n_mc_passes} passes)")
    mean_prob, std_map = run_tiled_mc_dropout(
        model_service, before_norm, after_norm, n_mc_passes, tile_size, overlap
    )

    # Reliable change map
    high_unc = std_map > uncertainty_threshold
    reliable_change = np.zeros_like(change_map)
    reliable_change[~high_unc & (mean_prob >= threshold)] = 1   # reliable change
    reliable_change[high_unc] = 2                                 # uncertain

    # Grad-CAM (run on center 256×256 tile or full image if small)
    logger.info("[UploadPipeline] Running Grad-CAM")
    cam_map = _run_gradcam_on_upload(model_service, before_norm, after_norm, tile_size)

    # Hotspots
    from ml.evaluation.hotspots import extract_hotspots
    logger.info("[UploadPipeline] Detecting hotspots")
    hotspots = extract_hotspots(change_map, mean_prob, std_map, min_area_pixels=10)

    # Statistics
    total_px = int(prob_map.size)
    changed_px = int(change_map.sum())
    uncertain_px = int((reliable_change == 2).sum())
    reliable_change_px = int((reliable_change == 1).sum())

    stats = {
        "total_pixels": total_px,
        "changed_pixels": changed_px,
        "change_pct": float(changed_px / total_px * 100),
        "mean_probability": float(mean_prob.mean()),
        "mean_uncertainty": float(std_map.mean()),
        "max_uncertainty": float(std_map.max()),
        "uncertain_pixels": uncertain_px,
        "uncertain_pct": float(uncertain_px / total_px * 100),
        "reliable_change_pixels": reliable_change_px,
        "reliable_change_pct": float(reliable_change_px / total_px * 100),
        "threshold_used": float(threshold),
        "n_mc_passes": n_mc_passes,
        "image_height": H,
        "image_width": W,
        "n_hotspots": len(hotspots),
    }

    # Build RGB previews from before/after (use first 3 bands as pseudo-RGB)
    before_rgb_arr = _make_rgb_preview(before_norm)
    after_rgb_arr = _make_rgb_preview(after_norm)

    return {
        "probability_map": prob_map,
        "change_map": change_map,
        "mean_prob": mean_prob,
        "uncertainty_std": std_map,
        "reliable_change": reliable_change,
        "cam_map": cam_map,
        "hotspots": hotspots,
        "stats": stats,
        "before_meta": before_meta,
        "after_meta": after_meta,
        "before_band_info": before_band_info,
        "after_band_info": after_band_info,
        "before_rgb": before_rgb_arr,
        "after_rgb": after_rgb_arr,
        "threshold": float(threshold),
        "caveat_uncertainty": (
            "Model uncertainty estimated using Monte Carlo Dropout. "
            "This reflects epistemic uncertainty, not ground-truth confidence."
        ),
        "caveat_gradcam": (
            "Highlighted regions indicate image regions contributing strongly to the model prediction. "
            "Grad-CAM is an attribution method, not a causal explanation."
        ),
        "priority_note": "MODEL-DERIVED PRIORITY SCORE — not an objectively optimal conservation score",
    }


def _run_gradcam_on_upload(
    model_service,
    before_norm: np.ndarray,
    after_norm: np.ndarray,
    tile_size: int = TILE_SIZE,
) -> np.ndarray:
    """Run Grad-CAM on a representative region of the uploaded image."""
    import torch
    import torch.nn.functional as F

    if model_service._gradcam is None:
        return np.zeros((before_norm.shape[1], before_norm.shape[2]), dtype=np.float32)

    _, H, W = before_norm.shape

    if H <= tile_size and W <= tile_size:
        # Small image: run directly
        pre_t = torch.from_numpy(before_norm).unsqueeze(0).to(model_service.device)
        post_t = torch.from_numpy(after_norm).unsqueeze(0).to(model_service.device)
    else:
        # Use center tile for Grad-CAM
        r0 = max(0, (H - tile_size) // 2)
        c0 = max(0, (W - tile_size) // 2)
        r1 = min(H, r0 + tile_size)
        c1 = min(W, c0 + tile_size)
        pre_patch = before_norm[:, r0:r1, c0:c1]
        post_patch = after_norm[:, r0:r1, c0:c1]
        pre_t = torch.from_numpy(pre_patch).unsqueeze(0).to(model_service.device)
        post_t = torch.from_numpy(post_patch).unsqueeze(0).to(model_service.device)

    try:
        cam_tile = model_service._gradcam.compute(pre_t, post_t)
    except Exception as e:
        logger.warning(f"[UploadPipeline] Grad-CAM failed: {e}")
        return np.zeros((H, W), dtype=np.float32)

    if H <= tile_size and W <= tile_size:
        cam_full = cam_tile
    else:
        # Place tile result into full-size canvas
        cam_full = np.zeros((H, W), dtype=np.float32)
        r0 = max(0, (H - tile_size) // 2)
        c0 = max(0, (W - tile_size) // 2)
        rh = cam_tile.shape[0]
        rw = cam_tile.shape[1]
        cam_full[r0:r0 + rh, c0:c0 + rw] = cam_tile

    return cam_full


def _make_rgb_preview(norm_arr: np.ndarray, max_dim: int = 256) -> list:
    """
    Make a small RGB preview from [4, H, W] normalized array.
    Uses bands 0,1,2 (B02=Blue, B03=Green, B04=Red → display as R,G,B).
    Returns a downsampled nested list scaled to [0, 255].
    """
    from PIL import Image

    rgb = norm_arr[:3]  # [3, H, W]

    # Clip to ~3 sigma for display
    for i in range(3):
        p2, p98 = np.nanpercentile(rgb[i], 2), np.nanpercentile(rgb[i], 98)
        rgb[i] = np.clip(rgb[i], p2, p98)
        if p98 > p2:
            rgb[i] = (rgb[i] - p2) / (p98 - p2)
        else:
            rgb[i] = np.zeros_like(rgb[i])

    rgb = np.clip(rgb, 0, 1)
    rgb_uint8 = (rgb * 255).astype(np.uint8)
    # [3, H, W] → [H, W, 3]
    rgb_uint8 = np.transpose(rgb_uint8, (1, 2, 0))

    H, W = rgb_uint8.shape[:2]
    if H > max_dim or W > max_dim:
        scale = max(H, W) / max_dim
        new_h = max(1, int(H / scale))
        new_w = max(1, int(W / scale))
        pil = Image.fromarray(rgb_uint8, "RGB")
        pil = pil.resize((new_w, new_h), Image.BILINEAR)
        rgb_uint8 = np.array(pil)

    return rgb_uint8.tolist()
