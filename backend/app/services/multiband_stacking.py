"""
multiband_stacking.py
Utilities for stacking multiple single-band Sentinel-2 GeoTIFFs
into a [4, H, W] array for model input.

Supports the OSCD100 workflow where each band is a separate .tif file.
Band detection is filename-based, not order-dependent.
"""
import os
import re
import logging
import numpy as np
from typing import Dict, List, Optional, Tuple

logger = logging.getLogger(__name__)

# ── Band name patterns ────────────────────────────────────────────────────────

SENTINEL2_ALL_BANDS = [
    "B01", "B02", "B03", "B04", "B05", "B06",
    "B07", "B08", "B8A", "B09", "B10", "B11", "B12",
]

REQUIRED_BANDS = ["B02", "B03", "B04", "B08"]

BAND_DESCRIPTIONS = {
    "B01": "Coastal aerosol (B01)",
    "B02": "Blue (B02)",
    "B03": "Green (B03)",
    "B04": "Red (B04)",
    "B05": "Vegetation Red Edge (B05)",
    "B06": "Vegetation Red Edge (B06)",
    "B07": "Vegetation Red Edge (B07)",
    "B08": "Near Infrared (B08)",
    "B8A": "Narrow NIR (B8A)",
    "B09": "Water vapour (B09)",
    "B10": "SWIR/Cirrus (B10)",
    "B11": "SWIR (B11)",
    "B12": "SWIR (B12)",
}


def detect_band_from_filename(filename: str) -> Optional[str]:
    """
    Detect which Sentinel-2 band a file contains based on its filename.

    Recognizes patterns like:
      B02.tif, b02.tif, B8A.tif, _B04_, _B04., ROI_0001_B02_10m.tif,
      T32TNT_20150703T101010_B02.tif, etc.

    Returns the canonical band name (e.g., "B02", "B8A") or None.
    """
    stem = os.path.splitext(os.path.basename(filename))[0].upper()

    # Try each known band — longer names first (B8A before B8 which isn't a band)
    candidates = sorted(SENTINEL2_ALL_BANDS, key=lambda b: -len(b))
    for band in candidates:
        bup = band.upper()
        pattern = r'(?:^|[^A-Z0-9])' + re.escape(bup) + r'(?:[^A-Z0-9]|$)'
        if re.search(pattern, stem):
            return band
    return None


def stack_bands_from_files(
    file_paths: List[str],
    filenames: List[str],
    required_bands: List[str] = REQUIRED_BANDS,
) -> Tuple[np.ndarray, Dict, Dict]:
    """
    Stack multiple single-band GeoTIFFs into a [N, H, W] float32 array
    in the order specified by required_bands.

    Validates:
    - All required bands are present
    - All band rasters have the same dimensions

    Args:
        file_paths: local paths to the uploaded temp files
        filenames:  original filenames for band detection
        required_bands: ordered list of bands to extract and stack

    Returns:
        stacked: [len(required_bands), H, W] float32
        combined_meta: rasterio-style metadata dict
        stack_info: dict with detection + validation details
    """
    try:
        import rasterio
    except ImportError:
        raise RuntimeError("rasterio is required for GeoTIFF reading.")

    # 1. Detect band for each file
    band_to_path: Dict[str, str] = {}
    band_to_filename: Dict[str, str] = {}
    extra_bands: List[str] = []

    for path, fname in zip(file_paths, filenames):
        band = detect_band_from_filename(fname)
        if band is None:
            raise ValueError(
                f"Cannot detect Sentinel-2 band from filename '{fname}'. "
                f"Please rename the file to include a band identifier (e.g. B02, B03, B04, B08)."
            )
        if band in band_to_path:
            raise ValueError(
                f"Band {band} is selected twice: '{band_to_filename[band]}' and '{fname}'. "
                f"Please select each band only once."
            )
        band_to_path[band] = path
        band_to_filename[band] = fname
        if band not in required_bands:
            extra_bands.append(band)

    # 2. Check required bands are present
    missing = [b for b in required_bands if b not in band_to_path]
    if missing:
        missing_desc = [BAND_DESCRIPTIONS.get(b, b) for b in missing]
        raise ValueError(
            f"Missing required band(s): {', '.join(missing_desc)}. "
            f"Please select files containing {', '.join(missing)}."
        )

    detected_bands = [b for b in SENTINEL2_ALL_BANDS if b in band_to_path]

    # 3. Read each required band and validate dimensions
    band_arrays: Dict[str, np.ndarray] = {}
    band_metas: Dict[str, Dict] = {}
    ref_h = ref_w = None

    leaflet_bounds = None
    wgs84_bounds = None

    for band in required_bands:
        path = band_to_path[band]
        try:
            with rasterio.open(path) as src:
                arr = src.read(1).astype(np.float32)  # [H, W] single band
                b_bounds = list(src.bounds) if src.bounds else None
                meta = {
                    "crs": str(src.crs) if src.crs else None,
                    "transform": list(src.transform)[:6] if src.transform else None,
                    "bounds": b_bounds,
                    "width": src.width,
                    "height": src.height,
                    "nodata": src.nodata,
                    "dtype": str(src.dtypes[0]),
                }
                if src.nodata is not None:
                    arr[arr == src.nodata] = np.nan

                if leaflet_bounds is None and src.crs and src.bounds:
                    try:
                        from rasterio.warp import transform_bounds
                        wgs = transform_bounds(src.crs, "EPSG:4326", *src.bounds)
                        wgs84_bounds = [float(wgs[0]), float(wgs[1]), float(wgs[2]), float(wgs[3])]
                        leaflet_bounds = [[float(wgs[1]), float(wgs[0])], [float(wgs[3]), float(wgs[2])]]
                    except Exception as e:
                        logger.warning(f"Could not compute WGS84 bounds for band {band}: {e}")
        except Exception as e:
            raise ValueError(
                f"Cannot read band {band} from '{band_to_filename[band]}': {type(e).__name__}: {e}"
            )

        h, w = arr.shape
        if ref_h is None:
            ref_h, ref_w = h, w
        elif h != ref_h or w != ref_w:
            raise ValueError(
                f"Band dimension mismatch: {required_bands[0]} is {ref_h}x{ref_w} "
                f"but {band} is {h}x{w}. All bands must have identical dimensions."
            )

        band_arrays[band] = arr
        band_metas[band] = meta

    # 4. Stack in required_bands order → [4, H, W]
    stacked = np.stack([band_arrays[b] for b in required_bands], axis=0)

    # 5. Build combined metadata (use first required band as primary)
    primary_meta = band_metas[required_bands[0]]
    combined_meta = {
        "crs": primary_meta["crs"],
        "transform": primary_meta["transform"],
        "bounds": primary_meta["bounds"],
        "wgs84_bounds": wgs84_bounds,
        "leaflet_bounds": leaflet_bounds,
        "width": ref_w,
        "height": ref_h,
        "count": len(required_bands),
        "nodata": primary_meta["nodata"],
        "band_descriptions": required_bands,
        "dtype": primary_meta["dtype"],
        "driver": "GTiff",
    }

    # 6. CRS alignment check across required bands
    crses = {b: band_metas[b]["crs"] for b in required_bands}
    unique_crses = set(v for v in crses.values() if v)
    crs_consistent = len(unique_crses) <= 1

    stack_info = {
        "stacking_method": "multi_file_by_band_name",
        "required_bands": required_bands,
        "detected_bands": detected_bands,
        "extra_bands": extra_bands,
        "band_filenames": {b: band_to_filename[b] for b in required_bands},
        "dimensions": {"height": ref_h, "width": ref_w},
        "crs_consistent_across_bands": crs_consistent,
        "per_band_crs": crses,
        "bounds": primary_meta["bounds"],
        "wgs84_bounds": wgs84_bounds,
        "leaflet_bounds": leaflet_bounds,
        "n_files": len(file_paths),
    }

    if extra_bands:
        stack_info["info_extra_bands"] = (
            f"{len(detected_bands)} Sentinel-2 bands detected. "
            f"The current model uses {', '.join(required_bands)}."
        )

    logger.info(
        f"[MultibandStack] Stacked {len(required_bands)} bands: {required_bands} "
        f"-> [{len(required_bands)}, {ref_h}, {ref_w}] | extra: {extra_bands}"
    )

    return stacked, combined_meta, stack_info


def validate_multiband_compat(
    before_stack_info: Dict,
    after_stack_info: Dict,
) -> Dict:
    """
    Validate spatial compatibility between before and after multi-file stacks.

    Returns a compat dict with spatial_alignment in:
      'verified' | 'partially_verified' | 'incompatible'
    """
    compat = {}

    bh = before_stack_info["dimensions"]["height"]
    bw = before_stack_info["dimensions"]["width"]
    ah = after_stack_info["dimensions"]["height"]
    aw = after_stack_info["dimensions"]["width"]

    if bh != ah or bw != aw:
        # Check if difference is small (within 64 pixels) — allow auto-crop
        diff_h = abs(bh - ah)
        diff_w = abs(bw - aw)
        if diff_h <= 64 and diff_w <= 64:
            min_h, min_w = min(bh, ah), min(bw, aw)
            compat["dimensions_compatible"] = True
            compat["shape"] = [min_h, min_w]
            compat["needs_crop"] = True
            compat["crop_shape"] = [min_h, min_w]
            compat["dimension_warning"] = (
                f"Image dimensions differed slightly ({bh}×{bw} vs {ah}×{aw}). "
                f"Both images will be automatically aligned to common overlap ({min_h}×{min_w})."
            )
        else:
            compat["spatial_alignment"] = "incompatible"
            compat["spatial_alignment_message"] = (
                f"Before dimensions ({bh}x{bw}) differ significantly from after dimensions ({ah}x{aw}). "
                "Please upload before and after images with compatible spatial dimensions."
            )
            compat["dimensions_compatible"] = False
            compat["shape"] = None
            return compat
    else:
        compat["dimensions_compatible"] = True
        compat["shape"] = [bh, bw]
        compat["needs_crop"] = False

    # CRS check — use B02 as reference band (first required band)
    before_crs = before_stack_info.get("per_band_crs", {}).get("B02") or None
    after_crs = after_stack_info.get("per_band_crs", {}).get("B02") or None

    if before_crs and after_crs:
        if before_crs == after_crs:
            compat["spatial_alignment"] = "verified"
            compat["crs"] = before_crs
            compat["spatial_alignment_message"] = (
                f"Spatial alignment verified. CRS: {before_crs}."
            )
        else:
            compat["spatial_alignment"] = "partially_verified"
            compat["crs_warning"] = (
                f"Before CRS ({before_crs}) differs from after CRS ({after_crs}). "
                "Results may be misaligned. Use imagery in the same CRS for best results."
            )
            compat["spatial_alignment_message"] = compat["crs_warning"]
    else:
        # No CRS — dimensions matched, but geographic alignment unverified
        compat["spatial_alignment"] = "partially_verified"
        compat["spatial_alignment_message"] = (
            "CRS metadata is unavailable for these files. "
            "Pixel-grid compatibility has been checked, but geographic alignment "
            "cannot be independently verified from CRS metadata."
        )

    # Propagate Leaflet bounds if available
    b_l_bounds = before_stack_info.get("leaflet_bounds")
    a_l_bounds = after_stack_info.get("leaflet_bounds")
    compat["leaflet_bounds"] = b_l_bounds or a_l_bounds
    compat["wgs84_bounds"] = before_stack_info.get("wgs84_bounds") or after_stack_info.get("wgs84_bounds")

    return compat


def make_true_color_preview(arr: np.ndarray, max_dim: int = 280) -> list:
    """
    Generate True Color RGB preview:
    Red = B04 (index 2), Green = B03 (index 1), Blue = B02 (index 0).
    Robust 2-98% percentile stretch with gamma correction ensures vibrant, visible imagery.
    """
    from PIL import Image

    # arr shape is [4, H, W] -> extract [B04, B03, B02]
    tc = np.stack([arr[2].copy(), arr[1].copy(), arr[0].copy()], axis=0)

    res = np.zeros_like(tc, dtype=np.float32)
    for i in range(3):
        valid = tc[i][~np.isnan(tc[i]) & ~np.isinf(tc[i])]
        if valid.size > 0:
            p2 = float(np.percentile(valid, 2))
            p98 = float(np.percentile(valid, 98))
            c = np.clip(np.nan_to_num(tc[i], nan=0.0), p2, p98)
            if p98 > p2:
                res[i] = (c - p2) / (p98 - p2)
            else:
                res[i] = np.zeros_like(c)

    # Gamma 0.8 contrast curve
    res = np.power(np.clip(res, 0.0, 1.0), 0.8)
    rgb_uint8 = (res * 255.0).astype(np.uint8).transpose(1, 2, 0)

    H, W = rgb_uint8.shape[:2]
    if H > max_dim or W > max_dim:
        scale = max(H, W) / max_dim
        new_h = max(1, int(H / scale))
        new_w = max(1, int(W / scale))
        pil = Image.fromarray(rgb_uint8, "RGB")
        pil = pil.resize((new_w, new_h), Image.BILINEAR)
        rgb_uint8 = np.array(pil)

    return rgb_uint8.tolist()


def make_false_color_preview(arr: np.ndarray, max_dim: int = 280) -> list:
    """
    Generate False Color NIR preview:
    Red = B08 (NIR, index 3), Green = B04 (Red, index 2), Blue = B03 (Green, index 1).
    Highlights vegetation biomass in vivid red/magenta tones.
    """
    from PIL import Image

    # arr shape is [4, H, W] -> extract [B08, B04, B03]
    fc = np.stack([arr[3].copy(), arr[2].copy(), arr[1].copy()], axis=0)

    res = np.zeros_like(fc, dtype=np.float32)
    for i in range(3):
        valid = fc[i][~np.isnan(fc[i]) & ~np.isinf(fc[i])]
        if valid.size > 0:
            p2 = float(np.percentile(valid, 2))
            p98 = float(np.percentile(valid, 98))
            c = np.clip(np.nan_to_num(fc[i], nan=0.0), p2, p98)
            if p98 > p2:
                res[i] = (c - p2) / (p98 - p2)
            else:
                res[i] = np.zeros_like(c)

    res = np.power(np.clip(res, 0.0, 1.0), 0.8)
    rgb_uint8 = (res * 255.0).astype(np.uint8).transpose(1, 2, 0)

    H, W = rgb_uint8.shape[:2]
    if H > max_dim or W > max_dim:
        scale = max(H, W) / max_dim
        new_h = max(1, int(H / scale))
        new_w = max(1, int(W / scale))
        pil = Image.fromarray(rgb_uint8, "RGB")
        pil = pil.resize((new_w, new_h), Image.BILINEAR)
        rgb_uint8 = np.array(pil)

    return rgb_uint8.tolist()

