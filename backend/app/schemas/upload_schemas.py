"""
upload_schemas.py
Pydantic response models for user-upload based inference endpoints.
"""
from pydantic import BaseModel, Field
from typing import Any, Dict, List, Optional


class FileCheckResult(BaseModel):
    readable: bool
    file_size_mb: Optional[float] = None
    shape: Optional[List[int]] = None
    n_bands: Optional[int] = None
    crs: Optional[str] = None
    nan_pct: Optional[float] = None
    warning: Optional[str] = None


class CompatibilityCheck(BaseModel):
    dimensions_compatible: bool
    crs_warning: Optional[str] = None
    resolution_warning: Optional[str] = None
    shape: Optional[List[int]] = None
    crs: Optional[str] = None


class BandDetectionInfo(BaseModel):
    n_input_bands: int
    required_bands: List[str]
    detection_method: str
    assumption: Optional[str] = None
    warning: Optional[str] = None


class ValidationError(BaseModel):
    code: str
    message: str


class ValidationResult(BaseModel):
    valid: bool
    before: Dict[str, Any] = {}
    after: Dict[str, Any] = {}
    compatibility: Dict[str, Any] = {}
    band_info: Dict[str, Any] = {}
    warnings: List[str] = []
    errors: List[ValidationError] = []
    # Summary for UI
    overall_status: str = "unknown"  # "good" | "warning" | "unsupported"
    summary_message: str = ""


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


class UploadStats(BaseModel):
    total_pixels: int
    changed_pixels: int
    change_pct: float
    mean_probability: float
    mean_uncertainty: float
    max_uncertainty: float
    uncertain_pixels: int
    uncertain_pct: float
    reliable_change_pixels: int
    reliable_change_pct: float
    threshold_used: float
    n_mc_passes: int
    image_height: int
    image_width: int
    n_hotspots: int


class UploadPredictResult(BaseModel):
    """Full result from user-upload inference pipeline."""
    success: bool = True
    # Maps (downsampled to ≤256×256 for JSON transport)
    probability_map: List[List[float]] = Field(default_factory=list)
    change_map: List[List[int]] = Field(default_factory=list)
    uncertainty_std: List[List[float]] = Field(default_factory=list)
    reliable_change: List[List[int]] = Field(default_factory=list)
    cam_map: List[List[float]] = Field(default_factory=list)
    # Previews (base64 PNG)
    before_rgb: List[List[List[int]]] = Field(default_factory=list)
    after_rgb: List[List[List[int]]] = Field(default_factory=list)
    # Structured results
    stats: Optional[UploadStats] = None
    hotspots: List[Dict[str, Any]] = Field(default_factory=list)
    # Metadata
    threshold: float = 0.5
    bands_used: List[str] = Field(default_factory=list)
    before_meta: Dict[str, Any] = Field(default_factory=dict)
    after_meta: Dict[str, Any] = Field(default_factory=dict)
    # Caveats
    caveat_uncertainty: str = ""
    caveat_gradcam: str = ""
    priority_note: str = ""


class UploadErrorResponse(BaseModel):
    success: bool = False
    error_code: str
    message: str


class UploadScenarioResult(BaseModel):
    success: bool = True
    scenario_type: str
    baseline_change_pct: float
    scenario_change_pct: float
    delta_change_pct: float
    baseline_mean_prob: float
    scenario_mean_prob: float
    diff_map: List[List[float]] = Field(default_factory=list)
    difference_stats: Dict[str, float] = Field(default_factory=dict)
    disclaimer: str = ""
