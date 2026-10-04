"""
model_service.py
Singleton model loader and inference service.
Loads the trained model once and serves all API requests.
"""
import os
import sys
import json
import base64
import io
import numpy as np
import torch
from typing import Dict, Optional, Tuple, Any
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", ".."))
sys.path.insert(0, os.path.join(PROJECT_ROOT, "backend"))
sys.path.insert(0, PROJECT_ROOT)

from ml.models.siamese_unet import build_model
from ml.datasets.oscd_dataset import OSCDDataset, load_split_indices
from ml.datasets.normalization import load_normalization_stats
from ml.evaluation.metrics import compute_metrics
from ml.evaluation.hotspots import extract_hotspots, post_process_predictions
from ml.uncertainty.mc_dropout import MCDropoutInference
from ml.explainability.gradcam import GradCAM
from ml.scenarios.counterfactual import ScenarioEngine


DATA_ROOT = os.path.join(PROJECT_ROOT, "data", "oscd100")
RESULTS_DIR = os.path.join(PROJECT_ROOT, "experiments", "results")
CKPT_DIR = os.path.join(PROJECT_ROOT, "experiments", "checkpoints")
FIGS_DIR = os.path.join(PROJECT_ROOT, "experiments", "figures")


class ModelService:
    """
    Singleton service for model inference.
    Loaded once at FastAPI startup.
    """
    _instance: Optional["ModelService"] = None

    def __init__(self):
        self.model = None
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.config = {}
        self.threshold = 0.5
        self.norm_stats = None
        self.train_indices = None
        self.val_indices = None
        self._datasets: Dict[str, OSCDDataset] = {}
        self._mc_inference: Optional[MCDropoutInference] = None
        self._gradcam: Optional[GradCAM] = None
        self._scenario_engine: Optional[ScenarioEngine] = None
        self.loaded = False
        self.load_error = None

    @classmethod
    def get_instance(cls) -> "ModelService":
        if cls._instance is None:
            cls._instance = ModelService()
        return cls._instance

    def load(self) -> bool:
        """Load model, config, and datasets. Returns True if successful."""
        try:
            self._load_config()
            self._load_model()
            self._load_datasets()
            self._init_inference_modules()
            self.loaded = True
            print(f"[ModelService] Loaded successfully. Model: {self.config.get('model_name')}")
            return True
        except Exception as e:
            self.load_error = str(e)
            print(f"[ModelService] Load error: {e}")
            import traceback
            traceback.print_exc()
            return False

    def _load_config(self):
        config_path = os.path.join(CKPT_DIR, "model_config.json")
        if os.path.exists(config_path):
            with open(config_path) as f:
                self.config = json.load(f)
        else:
            # Defaults
            self.config = {
                "model_type": "siamese",
                "model_name": "SiameseUNet",
                "in_channels": 4,
                "bands": ["B02", "B03", "B04", "B08"],
                "base_ch": 32,
                "dropout_rate": 0.3,
                "threshold": 0.5,
                "best_checkpoint": os.path.join(CKPT_DIR, "best_model.pth"),
            }

        # Load threshold
        thresh_path = os.path.join(RESULTS_DIR, "threshold.json")
        if os.path.exists(thresh_path):
            with open(thresh_path) as f:
                thresh_data = json.load(f)
            self.threshold = thresh_data.get("best_threshold", 0.5)
        else:
            self.threshold = self.config.get("threshold", 0.5)

        # Load normalization
        self.norm_stats = load_normalization_stats(RESULTS_DIR)

        # Load split info
        self.train_indices, self.val_indices = load_split_indices(RESULTS_DIR)

        print(f"[ModelService] Config: bands={self.config.get('bands')}, threshold={self.threshold:.3f}")

    def _load_model(self):
        ckpt_path = os.path.join(CKPT_DIR, "best_model.pth")
        bands = self.config.get("bands", ["B02", "B03", "B04", "B08"])
        in_ch = len(bands)
        base_ch = self.config.get("base_ch", 32)
        model_type = self.config.get("model_type", "siamese")
        dropout = self.config.get("dropout_rate", 0.3)

        self.model = build_model(
            model_type=model_type,
            in_channels=in_ch,
            base_ch=base_ch,
            dropout_rate=dropout,
        ).to(self.device)

        if os.path.exists(ckpt_path):
            ckpt = torch.load(ckpt_path, map_location=self.device, weights_only=False)
            self.model.load_state_dict(ckpt["model_state_dict"])
            print(f"[ModelService] Loaded checkpoint: {ckpt_path}")
        else:
            print(f"[ModelService] WARNING: No checkpoint found at {ckpt_path}. Using untrained model.")

        self.model.eval()

    def _load_datasets(self):
        if self.train_indices is None:
            print("[ModelService] WARNING: split_info.json not found. Datasets unavailable.")
            return

        bands = self.config.get("bands", ["B02", "B03", "B04", "B08"])
        try:
            self._datasets["train"] = OSCDDataset(
                DATA_ROOT, "train", bands=bands, augment=False,
                norm_stats=self.norm_stats, indices=self.train_indices
            )
            self._datasets["val"] = OSCDDataset(
                DATA_ROOT, "val", bands=bands, augment=False,
                norm_stats=self.norm_stats, indices=self.val_indices
            )
            self._datasets["test"] = OSCDDataset(
                DATA_ROOT, "test", bands=bands, augment=False,
                norm_stats=self.norm_stats, indices=None
            )
            print(f"[ModelService] Datasets: train={len(self._datasets['train'])}, "
                  f"val={len(self._datasets['val'])}, test={len(self._datasets['test'])}")
        except Exception as e:
            print(f"[ModelService] Dataset load error: {e}")

    def _init_inference_modules(self):
        if self.model is None:
            return
        self._mc_inference = MCDropoutInference(self.model, n_passes=20, device=self.device)
        try:
            self._gradcam = GradCAM(self.model)
        except Exception as e:
            print(f"[ModelService] GradCAM init warning: {e}")
        self._scenario_engine = ScenarioEngine(self.model, self.device, self.threshold)

    def get_sample(self, split: str, idx: int) -> Optional[Dict]:
        """Get a sample from the dataset."""
        ds = self._datasets.get(split)
        if ds is None or idx >= len(ds):
            return None
        return ds[idx]

    def predict(self, split: str, idx: int, threshold: Optional[float] = None) -> Dict:
        """Run change detection inference on a sample."""
        if not self.loaded:
            raise RuntimeError("Model not loaded")

        sample = self.get_sample(split, idx)
        if sample is None:
            raise ValueError(f"Sample {idx} not found in split '{split}'")

        pre = sample["pre"].unsqueeze(0).to(self.device)   # [1, C, H, W]
        post = sample["post"].unsqueeze(0).to(self.device)  # [1, C, H, W]
        label = sample["label"]  # [1, H, W]

        self.model.eval()
        with torch.no_grad():
            logits = self.model(pre, post)
            prob_map = torch.sigmoid(logits)[0, 0].cpu().numpy()  # [H, W]

        thresh = threshold if threshold is not None else self.threshold
        change_map = (prob_map >= thresh).astype(np.uint8)
        label_np = label[0].numpy()

        # Metrics if label available
        metrics = compute_metrics(prob_map, label_np, threshold=thresh)

        stats = {
            "total_pixels": int(prob_map.size),
            "changed_pixels": int(change_map.sum()),
            "change_pct": float(change_map.mean() * 100),
            "mean_probability": float(prob_map.mean()),
            "threshold_used": float(thresh),
        }

        return {
            "sample_index": idx,
            "split": split,
            "probability_map": prob_map,
            "change_map": change_map,
            "label": label_np,
            "stats": stats,
            "metrics": metrics,
        }

    def predict_uncertainty(
        self,
        split: str,
        idx: int,
        n_passes: int = 20,
        threshold: Optional[float] = None,
        uncertainty_threshold: float = 0.1,
    ) -> Dict:
        """Run MC Dropout uncertainty inference."""
        if not self.loaded:
            raise RuntimeError("Model not loaded")
        sample = self.get_sample(split, idx)
        if sample is None:
            raise ValueError(f"Sample {idx} not found in split '{split}'")

        pre = sample["pre"].unsqueeze(0)
        post = sample["post"].unsqueeze(0)
        thresh = threshold if threshold is not None else self.threshold

        if self._mc_inference is None:
            self._mc_inference = MCDropoutInference(self.model, n_passes=n_passes, device=self.device)
        self._mc_inference.n_passes = n_passes

        result = self._mc_inference.predict_with_uncertainty(
            pre, post, threshold=thresh, uncertainty_threshold=uncertainty_threshold
        )
        return result

    def explain(self, split: str, idx: int) -> Dict:
        """Run Grad-CAM explanation."""
        if not self.loaded:
            raise RuntimeError("Model not loaded")
        if self._gradcam is None:
            raise RuntimeError("GradCAM not initialized")

        sample = self.get_sample(split, idx)
        if sample is None:
            raise ValueError(f"Sample {idx} not found in split '{split}'")

        pre = sample["pre"].unsqueeze(0).to(self.device)
        post = sample["post"].unsqueeze(0).to(self.device)

        cam = self._gradcam.compute(pre, post)

        # Also get prediction
        self.model.eval()
        with torch.no_grad():
            prob_map = torch.sigmoid(self.model(pre, post))[0, 0].cpu().numpy()

        return {
            "sample_index": idx,
            "cam_map": cam,
            "prediction_map": prob_map,
            "caveat": (
                "Highlighted regions indicate image regions contributing strongly to the "
                "model prediction. Grad-CAM is an attribution method, not a causal explanation."
            ),
        }

    def detect_hotspots(
        self,
        split: str,
        idx: int,
        min_area_pixels: int = 10,
        n_passes: int = 20,
    ) -> Dict:
        """Detect spatial hotspots from predictions + uncertainty."""
        pred_result = self.predict(split, idx)
        change_map = pred_result["change_map"]
        prob_map = pred_result["probability_map"]

        unc_result = self.predict_uncertainty(split, idx, n_passes=n_passes)
        uncertainty = unc_result["std"]

        hotspots = extract_hotspots(change_map, prob_map, uncertainty, min_area_pixels)
        return {
            "sample_index": idx,
            "n_hotspots": len(hotspots),
            "hotspots": hotspots,
            "stats": pred_result["stats"],
        }

    def run_scenario(
        self,
        split: str,
        idx: int,
        scenario_type: str = "spectral_shift",
        pressure_pct: float = 100.0,
        scenario_params: Dict = None,
    ) -> Dict:
        """Run scenario sensitivity simulation."""
        if self._scenario_engine is None:
            raise RuntimeError("Scenario engine not initialized")

        sample = self.get_sample(split, idx)
        if sample is None:
            raise ValueError(f"Sample {idx} not found in split '{split}'")

        pre = sample["pre"].unsqueeze(0)
        post = sample["post"].unsqueeze(0)

        return self._scenario_engine.run_pressure_scenario(pre, post, pressure_pct=pressure_pct)

    def get_model_info(self) -> Dict:
        """Return model metadata."""
        n_params = sum(p.numel() for p in self.model.parameters()) if self.model else 0
        return {
            "model_name": self.config.get("model_name", "unknown"),
            "bands": self.config.get("bands", []),
            "n_params": n_params,
            "threshold": self.threshold,
            "n_mc_passes": 20,
            "best_val_f1": self.config.get("best_val_f1"),
            "best_val_iou": self.config.get("best_val_iou"),
            "checkpoint_path": self.config.get("best_checkpoint", ""),
            "timestamp": self.config.get("timestamp"),
            "status": "loaded" if self.loaded else f"error: {self.load_error}",
        }

    def get_dataset_status(self) -> Dict:
        """Return dataset availability info."""
        dataset_info_path = os.path.join(RESULTS_DIR, "dataset_info.json")
        if os.path.exists(dataset_info_path):
            with open(dataset_info_path) as f:
                info = json.load(f)
            return {
                "available": True,
                "n_train": info.get("n_train_samples", 0),
                "n_val": info.get("n_val_samples", 0),
                "n_test": info.get("n_test_samples", 0),
                "bands": info.get("all_bands", []),
                "image_shape": info.get("image_shape"),
                "is_synthetic": info.get("synthetic", False),
                "message": "Dataset loaded from TorchGeo OSCD",
            }
        return {
            "available": False,
            "n_train": 0, "n_val": 0, "n_test": 0,
            "bands": [], "image_shape": None,
            "is_synthetic": False,
            "message": "Dataset not found. Run setup_dataset.py first.",
        }

    def get_experiments(self) -> Dict:
        """Return experiment results from files."""
        result = {}
        # Training history
        hist_path = os.path.join(RESULTS_DIR, "training_history.json")
        if os.path.exists(hist_path):
            with open(hist_path) as f:
                result["training_history"] = json.load(f)
        # Final metrics
        metrics_path = os.path.join(RESULTS_DIR, "final_metrics.json")
        if os.path.exists(metrics_path):
            with open(metrics_path) as f:
                result["final_metrics"] = json.load(f)
        # Calibration
        cal_path = os.path.join(RESULTS_DIR, "calibration.json")
        if os.path.exists(cal_path):
            with open(cal_path) as f:
                result["calibration"] = json.load(f)
        return result


# Module-level singleton
_service: Optional[ModelService] = None


def get_model_service() -> ModelService:
    global _service
    if _service is None:
        _service = ModelService()
        _service.load()
    return _service
