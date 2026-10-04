"""
routes/upload.py — Multi-file Sentinel-2 upload routes for EcoTwin-XAI.

Each endpoint accepts List[UploadFile] so users can select individual
single-band GeoTIFFs (B02.tif, B03.tif, B04.tif, B08.tif).
"""
import os
import sys
import uuid
import logging
import tempfile
from pathlib import Path
from typing import List, Optional

import numpy as np
from fastapi import APIRouter, File, Form, HTTPException, UploadFile
from fastapi.responses import JSONResponse, Response

PROJECT_ROOT = os.path.abspath(
    os.path.join(os.path.dirname(__file__), "..", "..", "..")
)
sys.path.insert(0, os.path.join(PROJECT_ROOT, "backend"))
sys.path.insert(0, PROJECT_ROOT)

from app.services.model_service import get_model_service
from app.services.upload_inference_service import (
    validate_array,
    preprocess_for_inference,
    run_tiled_inference,
    run_tiled_mc_dropout,
    map_to_list_downsampled,
    map_to_list_binary_downsampled,
    _load_norm_stats,
    _run_gradcam_on_upload,
    _make_rgb_preview,
    UploadError,
    REQUIRED_BANDS,
    TILE_SIZE,
    DEFAULT_OVERLAP,
)
from app.services.multiband_stacking import (
    stack_bands_from_files,
    validate_multiband_compat,
    make_true_color_preview,
    make_false_color_preview,
)

logger = logging.getLogger(__name__)
router = APIRouter(prefix="/upload", tags=["Upload Inference"])

_session_cache: dict = {}
ALLOWED_EXTENSIONS = {".tif", ".tiff"}
MAX_FILE_SIZE_BYTES = 500 * 1024 * 1024


def _check_model():
    svc = get_model_service()
    if not svc.loaded:
        raise HTTPException(status_code=503, detail={
            "success": False, "error_code": "MODEL_NOT_LOADED",
            "message": "Prediction model not loaded. Complete training first.",
        })
    return svc


async def _save_upload(upload: UploadFile) -> str:
    ext = Path(upload.filename or "").suffix.lower()
    if ext not in ALLOWED_EXTENSIONS:
        raise HTTPException(status_code=422, detail={
            "success": False, "error_code": "INVALID_FORMAT",
            "message": f"Unsupported format '{ext}' in '{upload.filename}'. Upload .tif/.tiff only.",
        })
    content = await upload.read()
    if len(content) > MAX_FILE_SIZE_BYTES:
        raise HTTPException(status_code=413, detail={
            "success": False, "error_code": "FILE_TOO_LARGE",
            "message": f"'{upload.filename}' exceeds 500 MB limit.",
        })
    tmp = tempfile.NamedTemporaryFile(delete=False, suffix=ext)
    tmp.write(content)
    tmp.flush()
    tmp.close()
    return tmp.name


async def _save_all(uploads: List[UploadFile]):
    paths, names = [], []
    for u in uploads:
        p = await _save_upload(u)
        paths.append(p)
        names.append(u.filename or "")
    return paths, names


def _cleanup(paths: list):
    for p in paths:
        try:
            if p and os.path.exists(p):
                os.unlink(p)
        except Exception:
            pass


def _derive_status(compat: dict, errors: list, warnings: list):
    if errors:
        return "unsupported", errors[0]["message"]
    sa = compat.get("spatial_alignment", "partially_verified")
    if sa == "incompatible":
        return "unsupported", compat.get("spatial_alignment_message", "Spatial incompatibility.")
    if warnings or sa == "partially_verified":
        return "warning", f"{len(warnings)} warning(s) detected."
    return "good", "Images are valid and ready for analysis."


def _load_or_stack(paths: List[str], names: List[str], label: str):
    """
    Load imagery whether supplied as multiple single-band TIFFs or a single multi-band TIFF.
    """
    if len(paths) == 1:
        import rasterio
        with rasterio.open(paths[0]) as src:
            if src.count >= 4:
                arr = src.read().astype(np.float32)
                b_bounds = list(src.bounds) if src.bounds else None
                meta = {
                    "crs": str(src.crs) if src.crs else None,
                    "transform": list(src.transform)[:6] if src.transform else None,
                    "bounds": b_bounds,
                    "width": src.width,
                    "height": src.height,
                    "count": src.count,
                    "nodata": src.nodata,
                    "dtype": str(src.dtypes[0]),
                }
                leaflet_bounds = None
                wgs84_bounds = None
                if src.crs and src.bounds:
                    try:
                        from rasterio.warp import transform_bounds
                        wgs = transform_bounds(src.crs, "EPSG:4326", *src.bounds)
                        wgs84_bounds = [float(wgs[0]), float(wgs[1]), float(wgs[2]), float(wgs[3])]
                        leaflet_bounds = [[float(wgs[1]), float(wgs[0])], [float(wgs[3]), float(wgs[2])]]
                    except Exception:
                        pass
                meta["leaflet_bounds"] = leaflet_bounds
                meta["wgs84_bounds"] = wgs84_bounds

                from app.services.upload_inference_service import detect_and_extract_bands
                extracted, bi = detect_and_extract_bands(arr, meta)
                si = {
                    "stacking_method": "single_file_multiband",
                    "required_bands": REQUIRED_BANDS,
                    "detected_bands": REQUIRED_BANDS,
                    "dimensions": {"height": src.height, "width": src.width},
                    "per_band_crs": {"B02": meta["crs"]},
                    "bounds": b_bounds,
                    "leaflet_bounds": leaflet_bounds,
                    "wgs84_bounds": wgs84_bounds,
                    "n_files": 1,
                    "band_filenames": {b: names[0] for b in REQUIRED_BANDS},
                }
                return extracted, meta, si

    return stack_bands_from_files(paths, names)


def _run_validation_multiband(before_paths, before_names, after_paths, after_names):
    result = {
        "valid": False, "before": {}, "after": {},
        "compatibility": {}, "band_info": {},
        "warnings": [], "errors": [], "multiband": True,
    }
    try:
        try:
            before_arr, before_meta, before_si = _load_or_stack(before_paths, before_names, "before")
        except ValueError as e:
            result["errors"].append({"code": "BAND_ERROR_BEFORE", "message": f"Before imagery: {e}"})
            return result
        try:
            after_arr, after_meta, after_si = _load_or_stack(after_paths, after_names, "after")
        except ValueError as e:
            result["errors"].append({"code": "BAND_ERROR_AFTER", "message": f"After imagery: {e}"})
            return result

        try:
            before_ac = validate_array(before_arr, before_meta, "before imagery")
        except UploadError as e:
            result["errors"].append({"code": e.error_code, "message": e.message})
            return result
        try:
            after_ac = validate_array(after_arr, after_meta, "after imagery")
        except UploadError as e:
            result["errors"].append({"code": e.error_code, "message": e.message})
            return result

        compat = validate_multiband_compat(before_si, after_si)

        if not compat.get("dimensions_compatible"):
            result["errors"].append({
                "code": "DIMENSION_MISMATCH",
                "message": compat.get("spatial_alignment_message", "Dimension mismatch."),
            })
            return result

        if compat.get("dimension_warning"):
            result["warnings"].append(compat["dimension_warning"])

        if compat.get("crs_warning"):
            result["warnings"].append(compat["crs_warning"])
        elif compat.get("spatial_alignment") == "partially_verified":
            msg = compat.get("spatial_alignment_message", "")
            if msg:
                result["warnings"].append(msg)

        for side, ac in [("before", before_ac), ("after", after_ac)]:
            nan_pct = ac.get("nan_pct", 0)
            if nan_pct > 0:
                result["warnings"].append(f"{side.capitalize()}: {nan_pct:.2f}% missing values.")

        if before_si.get("info_extra_bands"):
            result["warnings"].insert(0, before_si["info_extra_bands"])

        # Generate True Color and False Color previews
        before_rgb = make_true_color_preview(before_arr)
        before_nir = make_false_color_preview(before_arr)
        after_rgb = make_true_color_preview(after_arr)
        after_nir = make_false_color_preview(after_arr)

        result["before"] = {
            "array": before_ac,
            "meta": {"crs": before_meta.get("crs"), "width": before_meta.get("width"),
                     "height": before_meta.get("height"), "n_bands": before_meta.get("count"),
                     "bounds": before_meta.get("bounds"), "leaflet_bounds": before_meta.get("leaflet_bounds")},
            "stack_info": before_si,
        }
        result["after"] = {
            "array": after_ac,
            "meta": {"crs": after_meta.get("crs"), "width": after_meta.get("width"),
                     "height": after_meta.get("height"), "n_bands": after_meta.get("count"),
                     "bounds": after_meta.get("bounds"), "leaflet_bounds": after_meta.get("leaflet_bounds")},
            "stack_info": after_si,
        }
        result["compatibility"] = compat
        result["before_rgb"] = before_rgb
        result["before_nir"] = before_nir
        result["after_rgb"] = after_rgb
        result["after_nir"] = after_nir
        result["leaflet_bounds"] = compat.get("leaflet_bounds")
        result["wgs84_bounds"] = compat.get("wgs84_bounds")

        result["band_info"] = {
            "before": {
                "detection_method": before_si.get("stacking_method", "multi_file_by_band_name"),
                "band_filenames": before_si.get("band_filenames", {}),
                "detected_bands": before_si.get("detected_bands", []),
                "extra_bands": before_si.get("extra_bands", []),
                "n_files": before_si.get("n_files", 0),
            },
            "after": {
                "detection_method": after_si.get("stacking_method", "multi_file_by_band_name"),
                "band_filenames": after_si.get("band_filenames", {}),
                "detected_bands": after_si.get("detected_bands", []),
                "extra_bands": after_si.get("extra_bands", []),
                "n_files": after_si.get("n_files", 0),
            },
        }

        status, msg = _derive_status(compat, result["errors"], result["warnings"])
        result["overall_status"] = status
        result["summary_message"] = msg
        result["valid"] = True

    except Exception as e:
        logger.exception("Unexpected error in multiband validation")
        result["errors"].append({"code": "INTERNAL_ERROR", "message": str(e)})

    return result


async def _run_pipeline_multiband(
    before_paths, before_names, after_paths, after_names, svc,
    n_mc_passes=20, uncertainty_threshold=0.1, overlap=DEFAULT_OVERLAP,
):
    norm_stats = _load_norm_stats()
    threshold = svc.threshold

    before_arr, before_meta, before_si = _load_or_stack(before_paths, before_names, "before")
    after_arr, after_meta, after_si = _load_or_stack(after_paths, after_names, "after")

    compat = validate_multiband_compat(before_si, after_si)
    if compat.get("needs_crop"):
        min_h, min_w = compat["crop_shape"]
        before_arr = before_arr[:, :min_h, :min_w]
        after_arr = after_arr[:, :min_h, :min_w]
        before_meta["height"], before_meta["width"] = min_h, min_w
        after_meta["height"], after_meta["width"] = min_h, min_w

    H, W = before_arr.shape[1], before_arr.shape[2]
    logger.info(f"[Pipeline] {H}x{W}, bands ready")

    # Generate visual previews
    before_rgb = make_true_color_preview(before_arr)
    before_nir = make_false_color_preview(before_arr)
    after_rgb = make_true_color_preview(after_arr)
    after_nir = make_false_color_preview(after_arr)

    before_norm, before_bi = preprocess_for_inference(before_arr, before_meta, norm_stats)
    after_norm, after_bi = preprocess_for_inference(after_arr, after_meta, norm_stats)
    before_bi.update({"stacking_method": before_si.get("stacking_method", "multi_file"), "band_filenames": before_si.get("band_filenames", {})})
    after_bi.update({"stacking_method": after_si.get("stacking_method", "multi_file"), "band_filenames": after_si.get("band_filenames", {})})

    prob_map = run_tiled_inference(svc, before_norm, after_norm, TILE_SIZE, overlap)
    change_map = (prob_map >= threshold).astype(np.uint8)

    mean_prob, std_map = run_tiled_mc_dropout(svc, before_norm, after_norm, n_mc_passes, TILE_SIZE, overlap)

    high_unc = std_map > uncertainty_threshold
    reliable_change = np.zeros_like(change_map)
    reliable_change[~high_unc & (mean_prob >= threshold)] = 1
    reliable_change[high_unc] = 2

    cam_map = _run_gradcam_on_upload(svc, before_norm, after_norm, TILE_SIZE)

    from ml.evaluation.hotspots import extract_hotspots
    hotspots = extract_hotspots(change_map, mean_prob, std_map, min_area_pixels=10)

    # Attach geographic coordinates to hotspots if geotransform is available
    raw_transform = before_meta.get("transform")
    if raw_transform and len(raw_transform) >= 6:
        for hs in hotspots:
            try:
                c_row, c_col = hs["centroid"]["row"], hs["centroid"]["col"]
                x = raw_transform[0] + c_col * raw_transform[1] + c_row * raw_transform[2]
                y = raw_transform[3] + c_col * raw_transform[4] + c_row * raw_transform[5]
                hs["centroid_geo"] = {"x": round(x, 6), "y": round(y, 6)}
            except Exception:
                pass

    total_px = int(prob_map.size)
    changed_px = int(change_map.sum())
    uncertain_px = int((reliable_change == 2).sum())
    reliable_px = int((reliable_change == 1).sum())

    stats = {
        "total_pixels": total_px,
        "changed_pixels": changed_px,
        "change_pct": float(changed_px / total_px * 100),
        "mean_probability": float(mean_prob.mean()),
        "mean_uncertainty": float(std_map.mean()),
        "max_uncertainty": float(std_map.max()),
        "uncertain_pixels": uncertain_px,
        "uncertain_pct": float(uncertain_px / total_px * 100),
        "reliable_change_pixels": reliable_px,
        "reliable_change_pct": float(reliable_px / total_px * 100),
        "threshold_used": float(threshold),
        "n_mc_passes": n_mc_passes,
        "image_height": H,
        "image_width": W,
        "n_hotspots": len(hotspots),
    }

    return {
        "probability_map": prob_map, "change_map": change_map,
        "uncertainty_std": std_map, "reliable_change": reliable_change,
        "cam_map": cam_map, "hotspots": hotspots, "stats": stats,
        "before_meta": before_meta, "after_meta": after_meta,
        "before_band_info": before_bi, "after_band_info": after_bi,
        "before_stack_info": before_si, "after_stack_info": after_si,
        "compatibility": compat,
        "before_rgb": before_rgb,
        "before_nir": before_nir,
        "after_rgb": after_rgb,
        "after_nir": after_nir,
        "threshold": float(threshold),
        "caveat_uncertainty": "Model uncertainty estimated using Monte Carlo Dropout.",
        "caveat_gradcam": "Grad-CAM is an attribution method, not a causal explanation.",
        "priority_note": "MODEL-DERIVED PRIORITY SCORE",
    }


@router.post("/validate")
async def validate_images(
    before_images: Optional[List[UploadFile]] = File(None),
    after_images: Optional[List[UploadFile]] = File(None),
    before_image: Optional[UploadFile] = File(None),
    after_image: Optional[UploadFile] = File(None),
):
    """Validate Sentinel-2 band files for before/after observation."""
    b_list = before_images if before_images else ([before_image] if before_image else [])
    a_list = after_images if after_images else ([after_image] if after_image else [])

    if not b_list or not a_list:
        raise HTTPException(status_code=422, detail={
            "success": False, "error_code": "MISSING_FILES",
            "message": "Please select both before and after Sentinel-2 image files.",
        })

    before_paths = after_paths = []
    try:
        before_paths, before_names = await _save_all(b_list)
        after_paths, after_names = await _save_all(a_list)
        result = _run_validation_multiband(before_paths, before_names, after_paths, after_names)
        return JSONResponse(content=_sanitize(result))
    except HTTPException:
        raise
    except Exception as e:
        logger.exception("Error in /upload/validate")
        raise HTTPException(status_code=500, detail={"success": False, "error_code": "INTERNAL_ERROR", "message": str(e)})
    finally:
        _cleanup(before_paths)
        _cleanup(after_paths)


@router.post("/predict")
async def upload_predict(
    before_images: Optional[List[UploadFile]] = File(None),
    after_images: Optional[List[UploadFile]] = File(None),
    before_image: Optional[UploadFile] = File(None),
    after_image: Optional[UploadFile] = File(None),
    n_mc_passes: int = Form(20),
    uncertainty_threshold: float = Form(0.1),
    tile_overlap: int = Form(32),
):
    """Full change detection pipeline on multi-file Sentinel-2 imagery."""
    svc = _check_model()
    b_list = before_images if before_images else ([before_image] if before_image else [])
    a_list = after_images if after_images else ([after_image] if after_image else [])

    if not b_list or not a_list:
        raise HTTPException(status_code=422, detail={
            "success": False, "error_code": "MISSING_FILES",
            "message": "Please select both before and after Sentinel-2 image files.",
        })

    before_paths = after_paths = []
    try:
        before_paths, before_names = await _save_all(b_list)
        after_paths, after_names = await _save_all(a_list)

        val = _run_validation_multiband(before_paths, before_names, after_paths, after_names)
        if not val["valid"]:
            err = val["errors"][0] if val["errors"] else {"code": "INVALID", "message": "Validation failed."}
            return JSONResponse(status_code=422, content={"success": False, "error_code": err["code"], "message": err["message"]})

        result = await _run_pipeline_multiband(
            before_paths, before_names, after_paths, after_names, svc,
            n_mc_passes=max(5, min(n_mc_passes, 50)),
            uncertainty_threshold=uncertainty_threshold,
            overlap=max(0, min(tile_overlap, 64)),
        )

        session_id = str(uuid.uuid4())
        _session_cache[session_id] = {
            "probability_map": result["probability_map"],
            "change_map": result["change_map"],
            "uncertainty_std": result["uncertainty_std"],
            "reliable_change": result["reliable_change"],
            "cam_map": result["cam_map"],
            "before_meta": result["before_meta"],
            "after_meta": result["after_meta"],
            "compatibility": result["compatibility"],
        }

        compat = result.get("compatibility", {})
        response = {
            "success": True,
            "session_id": session_id,
            "probability_map": map_to_list_downsampled(result["probability_map"]),
            "change_map": map_to_list_binary_downsampled(result["change_map"]),
            "uncertainty_std": map_to_list_downsampled(result["uncertainty_std"]),
            "reliable_change": map_to_list_binary_downsampled(result["reliable_change"].astype(np.float32) / 2.0),
            "cam_map": map_to_list_downsampled(result["cam_map"]),
            "before_rgb": result["before_rgb"],
            "before_nir": result["before_nir"],
            "after_rgb": result["after_rgb"],
            "after_nir": result["after_nir"],
            "stats": result["stats"],
            "hotspots": result["hotspots"][:20],
            "threshold": result["threshold"],
            "bands_used": REQUIRED_BANDS,
            "before_meta": {"crs": result["before_meta"].get("crs"), "width": result["before_meta"].get("width"),
                            "height": result["before_meta"].get("height"), "n_bands": result["before_meta"].get("count"),
                            "bounds": result["before_meta"].get("bounds"), "leaflet_bounds": result["before_meta"].get("leaflet_bounds")},
            "after_meta": {"crs": result["after_meta"].get("crs"), "width": result["after_meta"].get("width"),
                           "height": result["after_meta"].get("height"), "n_bands": result["after_meta"].get("count"),
                           "bounds": result["after_meta"].get("bounds"), "leaflet_bounds": result["after_meta"].get("leaflet_bounds")},
            "before_band_info": result["before_band_info"],
            "after_band_info": result["after_band_info"],
            "before_stack_info": result.get("before_stack_info", {}),
            "after_stack_info": result.get("after_stack_info", {}),
            "spatial_alignment": compat.get("spatial_alignment", "partially_verified"),
            "spatial_alignment_message": compat.get("spatial_alignment_message", ""),
            "leaflet_bounds": compat.get("leaflet_bounds"),
            "wgs84_bounds": compat.get("wgs84_bounds"),
            "caveat_uncertainty": result["caveat_uncertainty"],
            "caveat_gradcam": result["caveat_gradcam"],
            "priority_note": result["priority_note"],
        }
        return JSONResponse(content=_sanitize(response))

    except HTTPException:
        raise
    except UploadError as e:
        return JSONResponse(status_code=422, content={"success": False, "error_code": e.error_code, "message": e.message})
    except Exception as e:
        logger.exception("Error in /upload/predict")
        raise HTTPException(status_code=500, detail={"success": False, "error_code": "INFERENCE_ERROR",
                                                      "message": f"{type(e).__name__}: {e}"})
    finally:
        _cleanup(before_paths)
        _cleanup(after_paths)


@router.post("/scenario")
async def upload_scenario(
    before_images: Optional[List[UploadFile]] = File(None),
    after_images: Optional[List[UploadFile]] = File(None),
    before_image: Optional[UploadFile] = File(None),
    after_image: Optional[UploadFile] = File(None),
    scenario_type: str = Form("spectral_shift"),
    pressure_pct: float = Form(100.0),
):
    """Scenario sensitivity on uploaded images."""
    svc = _check_model()
    b_list = before_images if before_images else ([before_image] if before_image else [])
    a_list = after_images if after_images else ([after_image] if after_image else [])

    if not b_list or not a_list:
        raise HTTPException(status_code=422, detail={
            "success": False, "error_code": "MISSING_FILES",
            "message": "Please select both before and after Sentinel-2 image files.",
        })

    before_paths = after_paths = []
    try:
        before_paths, before_names = await _save_all(b_list)
        after_paths, after_names = await _save_all(a_list)

        import torch
        norm_stats = _load_norm_stats()
        before_arr, before_meta, before_si = _load_or_stack(before_paths, before_names, "before")
        after_arr, after_meta, after_si = _load_or_stack(after_paths, after_names, "after")

        compat = validate_multiband_compat(before_si, after_si)
        if compat.get("needs_crop"):
            min_h, min_w = compat["crop_shape"]
            before_arr = before_arr[:, :min_h, :min_w]
            after_arr = after_arr[:, :min_h, :min_w]
            before_meta["height"], before_meta["width"] = min_h, min_w
            after_meta["height"], after_meta["width"] = min_h, min_w

        before_norm, _ = preprocess_for_inference(before_arr, before_meta, norm_stats)
        after_norm, _ = preprocess_for_inference(after_arr, after_meta, norm_stats)
        pre_t = torch.from_numpy(before_norm).unsqueeze(0)
        post_t = torch.from_numpy(after_norm).unsqueeze(0)
        result = svc._scenario_engine.run_pressure_scenario(pre_t, post_t, pressure_pct=pressure_pct)
        diff_map = np.array(result["difference"]["map"])
        scale = max(1, max(*diff_map.shape) // 256)
        return {"success": True, "scenario_type": result["scenario_type"],
                "baseline_change_pct": result["baseline"]["change_pct"],
                "scenario_change_pct": result["scenario"]["change_pct"],
                "delta_change_pct": result["delta_change_pct"],
                "baseline_mean_prob": result["baseline"]["mean_probability"],
                "scenario_mean_prob": result["scenario"]["mean_probability"],
                "diff_map": diff_map[::scale, ::scale].tolist(),
                "difference_stats": {"pct_increased": result["difference"]["pct_increased"],
                                     "pct_decreased": result["difference"]["pct_decreased"],
                                     "pct_minimal": result["difference"]["pct_minimal"]},
                "disclaimer": result["disclaimer"]}
    except HTTPException:
        raise
    except UploadError as e:
        return JSONResponse(status_code=422, content={"success": False, "error_code": e.error_code, "message": e.message})
    except Exception as e:
        logger.exception("Error in /upload/scenario")
        raise HTTPException(status_code=500, detail={"success": False, "error_code": "SCENARIO_ERROR", "message": str(e)})
    finally:
        _cleanup(before_paths)
        _cleanup(after_paths)


@router.get("/export/{session_id}/{export_type}")
async def export_result(session_id: str, export_type: str):
    """Export result map as PNG."""
    if session_id not in _session_cache:
        raise HTTPException(status_code=404, detail={"success": False, "error_code": "SESSION_NOT_FOUND",
                                                      "message": "Session not found."})
    session = _session_cache[session_id]
    valid_types = {"change_map": ("change_map", "binary"), "probability_map": ("probability_map", "viridis"),
                   "uncertainty_map": ("uncertainty_std", "hot"), "cam_map": ("cam_map", "jet"),
                   "reliable_change": ("reliable_change", "viridis")}
    if export_type not in valid_types:
        raise HTTPException(status_code=400, detail={"success": False, "error_code": "INVALID_EXPORT_TYPE",
                                                      "message": f"Choose from: {', '.join(valid_types)}"})
    arr_key, colormap = valid_types[export_type]
    arr = session[arr_key]
    import io, matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from PIL import Image
    if colormap == "binary":
        img = Image.fromarray((np.clip(arr, 0, 1) * 255).astype(np.uint8), "L")
    else:
        rgba = (plt.get_cmap(colormap)(np.clip(arr, 0, 1)) * 255).astype(np.uint8)
        img = Image.fromarray(rgba[:, :, :3], "RGB")
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    buf.seek(0)
    return Response(content=buf.read(), media_type="image/png",
                    headers={"Content-Disposition": f'attachment; filename="{export_type}.png"'})


@router.get("/export_geotiff/{session_id}/{export_type}")
async def export_geotiff(session_id: str, export_type: str):
    """Export result map as fully georeferenced GeoTIFF with CRS and bounds preserved."""
    if session_id not in _session_cache:
        raise HTTPException(status_code=404, detail={"success": False, "error_code": "SESSION_NOT_FOUND",
                                                      "message": "Session not found."})
    session = _session_cache[session_id]
    valid_types = {
        "change_map": ("change_map", "uint8"),
        "probability_map": ("probability_map", "float32"),
        "uncertainty_map": ("uncertainty_std", "float32"),
        "reliable_change": ("reliable_change", "uint8"),
        "cam_map": ("cam_map", "float32"),
    }
    if export_type not in valid_types:
        raise HTTPException(status_code=400, detail={"success": False, "error_code": "INVALID_EXPORT_TYPE",
                                                      "message": f"Choose from: {', '.join(valid_types)}"})
    arr_key, dtype_str = valid_types[export_type]
    arr = session[arr_key]
    meta = session.get("before_meta") or {}

    import rasterio
    from rasterio.transform import Affine

    H, W = arr.shape
    crs = meta.get("crs") or "EPSG:4326"
    raw_transform = meta.get("transform")
    if raw_transform and len(raw_transform) >= 6:
        transform = Affine(*raw_transform[:6])
    else:
        transform = Affine.identity()

    out_arr = arr.astype(dtype_str)
    memfile = rasterio.io.MemoryFile()
    with memfile.open(
        driver="GTiff",
        height=H,
        width=W,
        count=1,
        dtype=dtype_str,
        crs=crs,
        transform=transform,
    ) as dst:
        dst.write(out_arr, 1)

    memfile.seek(0)
    data = memfile.read()
    return Response(
        content=data,
        media_type="image/tiff",
        headers={"Content-Disposition": f'attachment; filename="{export_type}_{session_id[:8]}.tif"'}
    )


@router.get("/demo_cities")
async def get_demo_cities():
    """Return available OSCD100 sample cities with B02, B03, B04, B08 band files."""
    import glob
    base = os.path.join(PROJECT_ROOT, "data", "oscd100", "Onera Satellite Change Detection dataset - Images")
    if not os.path.exists(base):
        base = os.path.join(os.path.dirname(__file__), "..", "..", "..", "data", "oscd100", "Onera Satellite Change Detection dataset - Images")

    cities = []
    candidates = ["aguasclaras", "bordeaux", "bercy", "brasilia", "beihai"]
    for c in candidates:
        c_dir = os.path.join(base, c)
        b_files = glob.glob(os.path.join(c_dir, "imgs_1", "*B0[2348]*.tif"))
        a_files = glob.glob(os.path.join(c_dir, "imgs_2", "*B0[2348]*.tif"))
        if len(b_files) >= 4 and len(a_files) >= 4:
            cities.append({
                "id": c,
                "name": c.capitalize(),
                "before_files": [os.path.basename(f) for f in sorted(b_files)],
                "after_files": [os.path.basename(f) for f in sorted(a_files)],
            })
    return {"success": True, "cities": cities}


@router.get("/demo_file/{city}/{side}/{filename}")
async def get_demo_file(city: str, side: str, filename: str):
    """Download a single band TIFF from OSCD100 dataset for testing."""
    base = os.path.join(PROJECT_ROOT, "data", "oscd100", "Onera Satellite Change Detection dataset - Images")
    if not os.path.exists(base):
        base = os.path.join(os.path.dirname(__file__), "..", "..", "..", "data", "oscd100", "Onera Satellite Change Detection dataset - Images")

    side_dir = "imgs_1" if side == "before" else "imgs_2"
    fpath = os.path.join(base, city, side_dir, filename)
    if not os.path.exists(fpath):
        raise HTTPException(status_code=404, detail="File not found")

    with open(fpath, "rb") as f:
        content = f.read()

    return Response(
        content=content,
        media_type="image/tiff",
        headers={"Content-Disposition": f'attachment; filename="{filename}"'}
    )





@router.post("/full_assessment")
async def upload_full_assessment(
    before_images: Optional[List[UploadFile]] = File(None),
    after_images: Optional[List[UploadFile]] = File(None),
    before_image: Optional[UploadFile] = File(None),
    after_image: Optional[UploadFile] = File(None),
    n_mc_passes: int = Form(20),
    uncertainty_threshold: float = Form(0.1),
    tile_overlap: int = Form(32),
):
    """
    Full product analysis pipeline: runs inference + explanation engine + recommendation engine.
    Returns a complete product-grade assessment with plain-language explanations.
    All values come from real model outputs — no fabricated data.
    """
    svc = _check_model()
    b_list = before_images if before_images else ([before_image] if before_image else [])
    a_list = after_images if after_images else ([after_image] if after_image else [])

    if not b_list or not a_list:
        raise HTTPException(status_code=422, detail={
            "success": False, "error_code": "MISSING_FILES",
            "message": "Please select both before and after image files.",
        })

    before_paths = after_paths = []
    try:
        before_paths, before_names = await _save_all(b_list)
        after_paths, after_names = await _save_all(a_list)

        # Run full ML pipeline
        result = await _run_pipeline_multiband(
            before_paths, before_names, after_paths, after_names, svc,
            n_mc_passes=max(5, min(n_mc_passes, 50)),
            uncertainty_threshold=uncertainty_threshold,
            overlap=max(0, min(tile_overlap, 64)),
        )

        # Compute Grad-CAM stats for explanation
        cam_map = result["cam_map"]
        cam_threshold = 0.3
        cam_stats = {
            "mean_activation": float(cam_map.mean()),
            "max_activation": float(cam_map.max()),
            "coverage_above_threshold": float((cam_map > cam_threshold).mean()),
        }

        stats = result["stats"]
        hotspots = result["hotspots"]

        # Generate plain-language explanation (deterministic, grounded in model outputs)
        try:
            from ml.explainability.explanation_engine import generate_explanation
            explanation = generate_explanation(
                stats=stats,
                hotspots=hotspots,
                cam_stats=cam_stats,
            )
        except Exception as ex:
            logger.warning(f"Explanation engine failed: {ex}")
            explanation = {"error": "Explanation engine unavailable", "detail": str(ex)}

        # Generate recommendations (rule-based, grounded in model outputs)
        try:
            from ml.recommendations.recommendation_engine import generate_recommendations
            recommendations = generate_recommendations(
                stats=stats,
                hotspots=hotspots,
            )
        except Exception as ex:
            logger.warning(f"Recommendation engine failed: {ex}")
            recommendations = []

        # Generate land-use outlook (pattern-based, clearly labeled as AI inference)
        try:
            from ml.explainability.explanation_engine import generate_land_use_outlook
            land_use_outlook = generate_land_use_outlook(
                stats=stats,
                hotspots=hotspots,
            )
        except Exception as ex:
            logger.warning(f"Land use outlook engine failed: {ex}")
            land_use_outlook = {"error": str(ex)}

        # Build session cache entry
        import uuid
        session_id = str(uuid.uuid4())
        _session_cache[session_id] = {
            "probability_map": result["probability_map"],
            "change_map": result["change_map"],
            "uncertainty_std": result["uncertainty_std"],
            "reliable_change": result["reliable_change"],
            "cam_map": result["cam_map"],
            "before_meta": result["before_meta"],
            "after_meta": result["after_meta"],
            "compatibility": result["compatibility"],
        }

        compat = result.get("compatibility", {})

        response = {
            "success": True,
            "session_id": session_id,
            "probability_map": map_to_list_downsampled(result["probability_map"]),
            "change_map": map_to_list_binary_downsampled(result["change_map"]),
            "uncertainty_std": map_to_list_downsampled(result["uncertainty_std"]),
            "reliable_change": map_to_list_binary_downsampled(
                result["reliable_change"].astype(np.float32) / 2.0
            ),
            "cam_map": map_to_list_downsampled(result["cam_map"]),
            "before_rgb": result["before_rgb"],
            "before_nir": result["before_nir"],
            "after_rgb": result["after_rgb"],
            "after_nir": result["after_nir"],
            "stats": stats,
            "hotspots": hotspots[:20],
            "threshold": result["threshold"],
            "bands_used": ["B02", "B03", "B04", "B08"],
            "before_meta": {
                "crs": result["before_meta"].get("crs"),
                "width": result["before_meta"].get("width"),
                "height": result["before_meta"].get("height"),
                "n_bands": result["before_meta"].get("count"),
                "bounds": result["before_meta"].get("bounds"),
                "leaflet_bounds": result["before_meta"].get("leaflet_bounds"),
            },
            "after_meta": {
                "crs": result["after_meta"].get("crs"),
                "width": result["after_meta"].get("width"),
                "height": result["after_meta"].get("height"),
                "n_bands": result["after_meta"].get("count"),
                "bounds": result["after_meta"].get("bounds"),
                "leaflet_bounds": result["after_meta"].get("leaflet_bounds"),
            },
            "spatial_alignment": compat.get("spatial_alignment", "partially_verified"),
            "spatial_alignment_message": compat.get("spatial_alignment_message", ""),
            "leaflet_bounds": compat.get("leaflet_bounds"),
            "wgs84_bounds": compat.get("wgs84_bounds"),
            # Product-grade explanation outputs
            "explanation": explanation,
            "recommendations": recommendations,
            "land_use_outlook": land_use_outlook,
            "cam_stats": cam_stats,
            # Scientific caveats (required)
            "caveat_uncertainty": (
                "Model uncertainty estimated using MC Dropout stochastic inference. "
                "This is a model-level uncertainty estimate, not ground-truth confidence."
            ),
            "caveat_gradcam": (
                "AI explanation map (Grad-CAM) is an attribution method showing where the "
                "model focused — not causal proof of real-world environmental change."
            ),
            "caveat_forecast": (
                "Any future outlook is a model-derived sensitivity projection, not a "
                "validated long-term forecast."
            ),
            "priority_note": "MODEL-DERIVED PRIORITY SCORE — not an objectively optimal ecological score.",
        }
        return JSONResponse(content=_sanitize(response))

    except HTTPException:
        raise
    except UploadError as e:
        return JSONResponse(status_code=422, content={
            "success": False, "error_code": e.error_code, "message": e.message
        })
    except Exception as e:
        logger.exception("Error in /upload/full_assessment")
        raise HTTPException(status_code=500, detail={
            "success": False, "error_code": "ASSESSMENT_ERROR",
            "message": f"{type(e).__name__}: {e}"
        })
    finally:
        _cleanup(before_paths)
        _cleanup(after_paths)


def _sanitize(obj):
    if isinstance(obj, dict):
        return {k: _sanitize(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [_sanitize(v) for v in obj]
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (np.floating,)):
        return float(obj)
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    if isinstance(obj, float) and (np.isnan(obj) or np.isinf(obj)):
        return None
    return obj
