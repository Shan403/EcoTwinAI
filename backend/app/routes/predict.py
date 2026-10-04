"""
routes/predict.py
Prediction, uncertainty, explanation, hotspots, and scenario routes.
"""
import numpy as np
from fastapi import APIRouter, HTTPException, Depends
from typing import Optional
import sys, os

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", "..")))
from app.schemas.schemas import (
    PredictRequest, PredictResponse, ChangeStats,
    UncertaintyRequest, UncertaintyResponse,
    ExplainRequest, GradCAMResponse,
    HotspotRequest, HotspotResponse, HotspotItem,
    ScenarioRequest, ScenarioResponse,
)
from app.services.model_service import get_model_service

router = APIRouter()


def _get_service():
    svc = get_model_service()
    if not svc.loaded:
        raise HTTPException(status_code=503, detail=f"Model not loaded: {svc.load_error}")
    return svc


@router.post("/predict")
async def predict(req: PredictRequest):
    """
    Run change detection on a dataset sample.
    Returns probability map, binary change map, and statistics.
    """
    svc = _get_service()
    try:
        result = svc.predict(req.split, req.sample_index, threshold=req.threshold)
    except ValueError as e:
        raise HTTPException(status_code=404, detail=str(e))

    prob_map = result["probability_map"]
    change_map = result["change_map"]
    stats = result["stats"]

    # Downsample large maps for JSON response (keep max 128x128 for speed)
    h, w = prob_map.shape
    if h > 128 or w > 128:
        from PIL import Image
        import numpy as np
        pil = Image.fromarray((prob_map * 255).astype(np.uint8)).resize((128, 128))
        prob_map_resp = (np.array(pil) / 255.0).tolist()
        pil2 = Image.fromarray((change_map * 255).astype(np.uint8)).resize((128, 128), Image.NEAREST)
        change_map_resp = (np.array(pil2) // 255).tolist()
    else:
        prob_map_resp = prob_map.tolist()
        change_map_resp = change_map.tolist()

    return {
        "sample_index": req.sample_index,
        "split": req.split,
        "probability_map": prob_map_resp,
        "change_map": change_map_resp,
        "stats": stats,
        "metrics": result.get("metrics", {}),
    }


@router.post("/predict/uncertainty")
async def predict_uncertainty(req: UncertaintyRequest):
    """
    Run MC Dropout uncertainty estimation.
    Returns mean probability, uncertainty (std), and reliable change map.
    """
    svc = _get_service()
    try:
        result = svc.predict_uncertainty(
            req.split, req.sample_index,
            n_passes=req.n_passes,
            threshold=req.threshold,
            uncertainty_threshold=req.uncertainty_threshold,
        )
    except ValueError as e:
        raise HTTPException(status_code=404, detail=str(e))

    h, w = result["mean_prob"].shape
    scale = max(1, h // 128)

    def downsample(arr, s):
        return arr[::s, ::s].tolist()

    return {
        "sample_index": req.sample_index,
        "n_passes": result["n_passes"],
        "mean_prob": downsample(result["mean_prob"], scale),
        "uncertainty_std": downsample(result["std"], scale),
        "reliable_change": downsample(result["reliable_change"].astype(float), scale),
        "stats": result["stats"],
        "caveat": result["caveat"],
    }


@router.post("/explain")
async def explain(req: ExplainRequest):
    """
    Generate Grad-CAM explanation for a sample.
    Returns CAM heatmap and prediction map.
    """
    svc = _get_service()
    try:
        result = svc.explain(req.split, req.sample_index)
    except ValueError as e:
        raise HTTPException(status_code=404, detail=str(e))
    except RuntimeError as e:
        raise HTTPException(status_code=503, detail=str(e))

    cam = result["cam_map"]
    pred = result["prediction_map"]

    h, w = cam.shape
    scale = max(1, h // 128)

    return {
        "sample_index": req.sample_index,
        "cam_map": cam[::scale, ::scale].tolist(),
        "prediction_map": pred[::scale, ::scale].tolist(),
        "caveat": result["caveat"],
    }


@router.post("/hotspots")
async def detect_hotspots(req: HotspotRequest):
    """
    Detect spatial change hotspots with priority scoring.
    """
    svc = _get_service()
    try:
        result = svc.detect_hotspots(
            req.split, req.sample_index,
            min_area_pixels=req.min_area_pixels,
            n_passes=req.n_passes,
        )
    except ValueError as e:
        raise HTTPException(status_code=404, detail=str(e))

    return {
        "sample_index": req.sample_index,
        "n_hotspots": result["n_hotspots"],
        "hotspots": result["hotspots"][:20],  # top 20
        "stats": result["stats"],
        "priority_note": "MODEL-DERIVED PRIORITY SCORE — not an objectively optimal conservation score",
    }


@router.post("/scenario")
async def run_scenario(req: ScenarioRequest):
    """
    Run model-level sensitivity / counterfactual simulation.
    Returns baseline, scenario, and difference results.
    """
    svc = _get_service()
    try:
        result = svc.run_scenario(
            req.split, req.sample_index,
            scenario_type=req.scenario_type,
            pressure_pct=req.pressure_pct,
            scenario_params=req.scenario_params,
        )
    except ValueError as e:
        raise HTTPException(status_code=404, detail=str(e))

    diff_map = np.array(result["difference"]["map"])
    h, w = diff_map.shape
    scale = max(1, h // 128)

    return {
        "sample_index": req.sample_index,
        "scenario_type": result["scenario_type"],
        "scenario_params": result["scenario_params"],
        "baseline_change_pct": result["baseline"]["change_pct"],
        "scenario_change_pct": result["scenario"]["change_pct"],
        "delta_change_pct": result["delta_change_pct"],
        "baseline_mean_prob": result["baseline"]["mean_probability"],
        "scenario_mean_prob": result["scenario"]["mean_probability"],
        "diff_mean": result["difference"]["mean"],
        "diff_map": diff_map[::scale, ::scale].tolist(),
        "difference_stats": {
            "pct_increased": result["difference"]["pct_increased"],
            "pct_decreased": result["difference"]["pct_decreased"],
            "pct_minimal": result["difference"]["pct_minimal"],
        },
        "disclaimer": result["disclaimer"],
        "label": result["label"],
    }
