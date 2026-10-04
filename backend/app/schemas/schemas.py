"""
schemas.py
Pydantic schemas for all API request/response models.
"""
from pydantic import BaseModel, Field
from typing import List, Dict, Optional, Any


# ── Request schemas ──────────────────────────────────────────────────────────

class PredictRequest(BaseModel):
    """Request for /predict endpoint."""
    sample_index: int = Field(default=0, description="Index of sample in test split")
    split: str = Field(default="test", description="Dataset split: train, val, or test")
    threshold: Optional[float] = Field(default=None, description="Override decision threshold (None=use saved)")


class UncertaintyRequest(BaseModel):
    """Request for /predict/uncertainty endpoint."""
    sample_index: int = Field(default=0)
    split: str = Field(default="test")
    n_passes: int = Field(default=20, ge=5, le=100)
    threshold: Optional[float] = Field(default=None)
    uncertainty_threshold: float = Field(default=0.1, ge=0.0, le=1.0)


class ExplainRequest(BaseModel):
    """Request for /explain endpoint."""
    sample_index: int = Field(default=0)
    split: str = Field(default="test")


class HotspotRequest(BaseModel):
    """Request for /hotspots endpoint."""
    sample_index: int = Field(default=0)
    split: str = Field(default="test")
    min_area_pixels: int = Field(default=10, ge=1)
    n_passes: int = Field(default=20)


class ScenarioRequest(BaseModel):
    """Request for /scenario endpoint."""
    sample_index: int = Field(default=0)
    split: str = Field(default="test")
    scenario_type: str = Field(default="spectral_shift",
                                description="One of: spectral_shift, band_scale, pre_post_blend, noise_injection")
    pressure_pct: float = Field(default=100.0, ge=50.0, le=150.0,
                                 description="Simulated change pressure (80-120%)")
    scenario_params: Dict[str, Any] = Field(default_factory=dict)


# ── Response schemas ─────────────────────────────────────────────────────────

class ChangeStats(BaseModel):
    total_pixels: int
    changed_pixels: int
    change_pct: float
    mean_probability: float
    threshold_used: float


class PredictResponse(BaseModel):
    sample_index: int
    split: str
    probability_map: List[List[float]]   # [H, W]
    change_map: List[List[int]]          # [H, W] binary
    stats: ChangeStats
    image_b64: Optional[str] = None      # base64 PNG of visualization


class UncertaintyResponse(BaseModel):
    sample_index: int
    n_passes: int
    mean_prob: List[List[float]]
    uncertainty_std: List[List[float]]
    reliable_change: List[List[int]]     # 0=no_change, 1=change, 2=uncertain
    stats: Dict[str, Any]
    caveat: str


class GradCAMResponse(BaseModel):
    sample_index: int
    cam_map: List[List[float]]           # [H, W] in [0, 1]
    prediction_map: List[List[float]]
    caveat: str = "Highlighted regions indicate image regions contributing strongly to the model prediction. Grad-CAM is an attribution method, not a causal explanation."


class HotspotItem(BaseModel):
    id: int
    rank: int
    area_pixels: int
    area_m2: float
    area_ha: float
    mean_change_probability: float
    max_change_probability: float
    mean_uncertainty: float
    priority_score: float
    centroid: Dict[str, float]
    bbox: Dict[str, int]


class HotspotResponse(BaseModel):
    sample_index: int
    n_hotspots: int
    hotspots: List[HotspotItem]
    priority_note: str = "MODEL-DERIVED PRIORITY SCORE — not an objectively optimal conservation score"


class ScenarioResponse(BaseModel):
    sample_index: int
    scenario_type: str
    baseline_change_pct: float
    scenario_change_pct: float
    delta_change_pct: float
    baseline_mean_prob: float
    scenario_mean_prob: float
    diff_mean: float
    disclaimer: str


class ModelInfo(BaseModel):
    model_name: str
    bands: List[str]
    n_params: int
    threshold: float
    n_mc_passes: int
    best_val_f1: Optional[float]
    best_val_iou: Optional[float]
    checkpoint_path: str
    timestamp: Optional[str]
    status: str


class DatasetStatus(BaseModel):
    available: bool
    n_train: int
    n_val: int
    n_test: int
    bands: List[str]
    image_shape: Optional[List[int]]
    is_synthetic: bool
    message: str


class ExperimentSummary(BaseModel):
    exp_name: str
    model: str
    bands: List[str]
    best_val_f1: float
    best_val_iou: float
    threshold: float
    epochs_trained: int
    timestamp: Optional[str] = None


class FinalMetrics(BaseModel):
    split: str
    precision: float
    recall: float
    f1: float
    iou: float
    dice: float
    accuracy: float
    threshold: float
    model: str
