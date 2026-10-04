"""
counterfactual.py
Model-level sensitivity / counterfactual simulation engine.

IMPORTANT: These are MODEL-LEVEL SENSITIVITY SIMULATIONS only.
OSCD100 does NOT contain population density, NPP, roads, landmarks,
elevation, slope, or other environmental predictor variables.
Therefore this engine operates ONLY on:
  - Actual model inputs (spectral band values)
  - Model-level parameters (dropout rate)

The scenarios are perturbations of the actual post-event image and/or the
pre-event image. The model re-runs inference on the perturbed inputs.

DISCLAIMER (must be shown in UI):
"This is a model-level sensitivity simulation. Changes to simulated parameters
reflect changes in model inputs, NOT real-world environmental interventions.
This should not be interpreted as a causal environmental forecast."

Available scenario types:
  1. spectral_shift:     Add/subtract a value to all bands (simulates sensor offset,
                         atmospheric effects, or general change pressure)
  2. band_scale:         Multiply specific bands by a factor (simulates
                         change in specific spectral signature)
  3. pre_post_blend:     Blend pre/post images (simulates partial change)
  4. noise_injection:    Add Gaussian noise to post image (simulates
                         sensor uncertainty or environmental variability)
"""
import numpy as np
import torch
import torch.nn as nn
from typing import Dict, Optional, List, Tuple
import json
import os


SCENARIO_DISCLAIMER = (
    "MODEL-LEVEL COUNTERFACTUAL / SENSITIVITY SIMULATION. "
    "This is a model-level sensitivity simulation. Changes to simulated parameters "
    "reflect perturbations of model inputs, NOT real-world environmental interventions. "
    "This output should not be interpreted as a causal environmental forecast."
)

SCENARIO_TYPES = {
    "spectral_shift": "Add/subtract a constant to all post-image bands",
    "band_scale": "Multiply all post-image bands by a scale factor",
    "pre_post_blend": "Blend pre/post images (simulates reduced change)",
    "noise_injection": "Add Gaussian noise to post image",
}


class ScenarioEngine:
    """
    Model-level sensitivity simulation engine.

    Applies controlled, configurable perturbations to model inputs
    and measures the change in predicted change probability.

    All perturbations are applied to the actual model inputs (tensors)
    and the model re-runs inference on perturbed data.
    """

    def __init__(self, model: nn.Module, device: torch.device, threshold: float = 0.5):
        self.model = model
        self.device = device
        self.threshold = threshold
        print(f"[ScenarioEngine] Ready. Threshold={threshold}")

    def _predict(self, pre: torch.Tensor, post: torch.Tensor) -> np.ndarray:
        """Run inference and return probability map [H, W]."""
        self.model.eval()
        with torch.no_grad():
            logits = self.model(pre.to(self.device), post.to(self.device))
            probs = torch.sigmoid(logits).cpu().numpy()[0, 0]  # [H, W]
        return probs

    def run_scenario(
        self,
        pre: torch.Tensor,
        post: torch.Tensor,
        scenario_type: str,
        scenario_params: Dict,
    ) -> Dict:
        """
        Run a single scenario simulation.

        Args:
            pre: [1, C, H, W] pre-event image (normalized)
            post: [1, C, H, W] post-event image (normalized)
            scenario_type: One of SCENARIO_TYPES keys
            scenario_params: Dict of parameters for the scenario

        Returns:
            Dict with baseline, scenario, difference results
        """
        # Baseline prediction
        baseline_prob = self._predict(pre, post)

        # Apply perturbation
        post_perturbed = self._apply_perturbation(post.clone(), scenario_type, scenario_params)

        # Scenario prediction
        scenario_prob = self._predict(pre, post_perturbed)

        # Difference map
        diff_map = scenario_prob - baseline_prob

        # Statistics
        baseline_change_pct = float((baseline_prob >= self.threshold).mean() * 100)
        scenario_change_pct = float((scenario_prob >= self.threshold).mean() * 100)
        diff_mean = float(diff_map.mean())
        diff_max = float(diff_map.max())
        diff_min = float(diff_map.min())

        return {
            "scenario_type": scenario_type,
            "scenario_params": scenario_params,
            "baseline": {
                "mean_probability": float(baseline_prob.mean()),
                "change_pct": baseline_change_pct,
                "probability_map": baseline_prob.tolist(),
            },
            "scenario": {
                "mean_probability": float(scenario_prob.mean()),
                "change_pct": scenario_change_pct,
                "probability_map": scenario_prob.tolist(),
            },
            "difference": {
                "map": diff_map.tolist(),
                "mean": diff_mean,
                "max": diff_max,
                "min": diff_min,
                "pct_increased": float((diff_map > 0.05).mean() * 100),
                "pct_decreased": float((diff_map < -0.05).mean() * 100),
                "pct_minimal": float((np.abs(diff_map) <= 0.05).mean() * 100),
            },
            "delta_change_pct": scenario_change_pct - baseline_change_pct,
            "disclaimer": SCENARIO_DISCLAIMER,
            "label": "MODEL-PREDICTED DIFFERENCE",
        }

    def _apply_perturbation(
        self,
        post: torch.Tensor,
        scenario_type: str,
        params: Dict,
    ) -> torch.Tensor:
        """Apply a perturbation to the post-event image tensor."""
        post_np = post.cpu().numpy()  # [1, C, H, W]

        if scenario_type == "spectral_shift":
            # shift: float in [-1, 1] (normalized units)
            shift = float(params.get("shift", 0.1))
            post_np = post_np + shift

        elif scenario_type == "band_scale":
            # scale: float (e.g., 1.2 = +20%, 0.8 = -20%)
            scale = float(params.get("scale", 1.0))
            post_np = post_np * scale

        elif scenario_type == "pre_post_blend":
            # alpha: blending weight (0=all pre, 1=all post)
            alpha = float(params.get("alpha", 0.5))
            pre_np = params.get("pre_tensor")
            if pre_np is not None:
                pre_np_arr = pre_np.cpu().numpy()
                post_np = alpha * post_np + (1 - alpha) * pre_np_arr
            else:
                # Simulate reduced change by scaling toward zero
                post_np = alpha * post_np

        elif scenario_type == "noise_injection":
            # std: noise standard deviation (in normalized units)
            std = float(params.get("std", 0.05))
            noise = np.random.normal(0, std, post_np.shape).astype(np.float32)
            post_np = post_np + noise

        else:
            raise ValueError(f"Unknown scenario type: {scenario_type}. "
                           f"Valid: {list(SCENARIO_TYPES.keys())}")

        return torch.from_numpy(post_np.astype(np.float32))

    def run_pressure_scenario(
        self,
        pre: torch.Tensor,
        post: torch.Tensor,
        pressure_pct: float = 100.0,
    ) -> Dict:
        """
        Convenience method: simulate change pressure as a spectral shift.

        pressure_pct: 80=reduced pressure (-20%), 100=baseline, 120=increased pressure (+20%)

        Maps pressure percentage to a spectral shift of the post-event image.
        Interpretation: Higher spectral divergence from pre → more predicted change.
        """
        # Convert pressure % to normalized shift
        # 100% = no shift (baseline)
        # 120% = +0.2 shift (increased spectral divergence)
        # 80% = -0.2 shift (decreased spectral divergence)
        shift = (pressure_pct / 100.0 - 1.0) * 0.2

        return self.run_scenario(
            pre, post,
            scenario_type="spectral_shift",
            scenario_params={
                "shift": shift,
                "pressure_pct": pressure_pct,
                "description": (
                    f"Simulated change pressure at {pressure_pct:.0f}% of baseline. "
                    f"Implemented as spectral shift={shift:.3f} on post-event image. "
                    "NOT a real environmental intervention."
                ),
            },
        )
