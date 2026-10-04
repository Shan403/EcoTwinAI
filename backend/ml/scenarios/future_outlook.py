"""
future_outlook.py
Model-derived future change outlook engine for EcoTwin-XAI.

Uses the existing scenario/sensitivity engine to produce model-level
projections — explicitly NOT validated long-term forecasts.

All outputs must be clearly labeled:
  MODEL-DERIVED FUTURE CHANGE OUTLOOK

Not:
  "Guaranteed future environmental change"
  "Scientific forecast"
  "The area WILL change"

The current OSCD100 model is a binary change-detection model.
This engine uses controlled input sensitivity variations to project
how the model's predictions would shift under different assumed conditions.
"""

from typing import Dict, Any, Optional, List
import numpy as np


# ── Scenario descriptions ─────────────────────────────────────────────────────

SCENARIO_DESCRIPTIONS = {
    "spectral_shift": {
        "name": "Increased Change Signal",
        "plain_name": "Elevated change signal sensitivity",
        "description": (
            "Simulates a condition where the spectral difference between before and after "
            "observations is intensified. This may represent stronger or more widespread change "
            "in the input imagery."
        ),
    },
    "band_scale": {
        "name": "Spectral Scaling",
        "plain_name": "Altered spectral balance",
        "description": (
            "Simulates a condition where the overall spectral balance of the imagery is shifted. "
            "This may affect how the model perceives contrast between before and after images."
        ),
    },
    "pre_post_blend": {
        "name": "Before/After Blending",
        "plain_name": "Reduced spectral contrast",
        "description": (
            "Simulates a condition where the difference between before and after observations "
            "is partially blended, representing reduced spectral contrast."
        ),
    },
    "noise_injection": {
        "name": "Noise Sensitivity",
        "plain_name": "Increased image noise",
        "description": (
            "Simulates a condition of elevated image noise or atmospheric interference. "
            "This tests model robustness to degraded input quality."
        ),
    },
}


PRESSURE_INTERPRETATIONS = {
    (0, 50): "substantially reduced change signal",
    (50, 80): "moderately reduced change signal",
    (80, 120): "near-baseline change signal",
    (120, 150): "moderately elevated change signal",
    (150, 200): "substantially elevated change signal",
}


def _pressure_label(pressure_pct: float) -> str:
    for (lo, hi), label in PRESSURE_INTERPRETATIONS.items():
        if lo <= pressure_pct < hi:
            return label
    return "altered change signal"


# ── Main outlook generator ────────────────────────────────────────────────────

def generate_future_outlook(
    scenario_result: Dict[str, Any],
    scenario_type: str = "spectral_shift",
    pressure_pct: float = 100.0,
) -> Dict[str, Any]:
    """
    Generate a model-derived future change outlook from scenario results.

    Args:
        scenario_result: Result from the scenario engine
        scenario_type: Type of scenario applied
        pressure_pct: Pressure level (100 = baseline)

    Returns:
        Structured future outlook dict with all required disclaimers.
    """
    baseline = float(scenario_result.get("baseline_change_pct", 0))
    scenario = float(scenario_result.get("scenario_change_pct", 0))
    delta = float(scenario_result.get("delta_change_pct", 0))
    baseline_prob = float(scenario_result.get("baseline_mean_prob", 0))
    scenario_prob = float(scenario_result.get("scenario_mean_prob", 0))
    diff_stats = scenario_result.get("difference_stats", {})

    pct_increased = float(diff_stats.get("pct_increased", 0))
    pct_decreased = float(diff_stats.get("pct_decreased", 0))
    pct_minimal = float(diff_stats.get("pct_minimal", 100))

    scenario_info = SCENARIO_DESCRIPTIONS.get(
        scenario_type,
        {"name": scenario_type, "plain_name": scenario_type, "description": ""}
    )
    pressure_desc = _pressure_label(pressure_pct)

    # Determine trend
    if abs(delta) < 0.5:
        trend = "stable"
        trend_summary = "The model's predicted change signal remains stable under this scenario."
        trend_color = "neutral"
    elif delta > 0:
        trend = "increasing"
        trend_summary = (
            f"Under this scenario, the model projects an increase in predicted change signal "
            f"of {delta:.1f} percentage points ({baseline:.1f}% → {scenario:.1f}%)."
        )
        trend_color = "warning"
    else:
        trend = "decreasing"
        trend_summary = (
            f"Under this scenario, the model projects a decrease in predicted change signal "
            f"of {abs(delta):.1f} percentage points ({baseline:.1f}% → {scenario:.1f}%)."
        )
        trend_color = "positive"

    # Spatial breakdown
    spatial_description = _spatial_breakdown(pct_increased, pct_decreased, pct_minimal)

    return {
        "scenario_name": scenario_info["name"],
        "scenario_plain_name": scenario_info["plain_name"],
        "scenario_description": scenario_info["description"],
        "pressure_pct": pressure_pct,
        "pressure_description": pressure_desc,
        "current_change_pct": baseline,
        "projected_change_pct": scenario,
        "delta_pct": delta,
        "current_mean_prob": baseline_prob,
        "projected_mean_prob": scenario_prob,
        "trend": trend,
        "trend_summary": trend_summary,
        "trend_color": trend_color,
        "spatial_description": spatial_description,
        "pct_increased": pct_increased,
        "pct_decreased": pct_decreased,
        "pct_minimal": pct_minimal,
        "interpretation": _generate_interpretation(
            trend, delta, scenario_type, pct_increased, pct_decreased
        ),
        "disclaimer": (
            "This is a MODEL-DERIVED FUTURE CHANGE OUTLOOK based on controlled "
            "input sensitivity assumptions. It is NOT a validated forecast of actual "
            "future environmental change. "
            "The underlying model (EcoTwin-XAI Siamese CNN) is a binary "
            "change-detection model trained on OSCD100 satellite imagery — it is not "
            "a validated long-term forecasting model. "
            "Do not interpret this as a guarantee of future land-cover change."
        ),
        "methodology_note": (
            "The outlook is generated by modifying model input sensitivity and "
            "re-running inference. The 'pressure' parameter controls the intensity "
            "of the applied sensitivity modification."
        ),
    }


def _spatial_breakdown(
    pct_increased: float,
    pct_decreased: float,
    pct_minimal: float,
) -> str:
    parts = []
    if pct_increased > 5:
        parts.append(
            f"approximately {pct_increased:.1f}% of the area shows increased "
            "predicted change probability"
        )
    if pct_decreased > 5:
        parts.append(
            f"approximately {pct_decreased:.1f}% shows decreased "
            "predicted change probability"
        )
    if pct_minimal > 50:
        parts.append(
            f"approximately {pct_minimal:.1f}% shows minimal change in prediction"
        )
    if not parts:
        return "The model prediction shows minimal spatial variation under this scenario."
    return "Spatially, " + ", and ".join(parts) + "."


def _generate_interpretation(
    trend: str,
    delta: float,
    scenario_type: str,
    pct_increased: float,
    pct_decreased: float,
) -> str:
    scenario_info = SCENARIO_DESCRIPTIONS.get(
        scenario_type,
        {"plain_name": "the applied sensitivity modification"}
    )
    plain_name = scenario_info["plain_name"]

    if trend == "stable":
        return (
            f"The model's change prediction is relatively insensitive to {plain_name}. "
            "This suggests the detected change pattern is consistent regardless of this "
            "particular sensitivity variation."
        )
    elif trend == "increasing":
        return (
            f"Under {plain_name}, the model projects that the change signal would "
            f"increase by {delta:.1f} percentage points. "
            f"This projection is model-level only and should not be interpreted as "
            "a guaranteed real-world outcome."
        )
    else:
        return (
            f"Under {plain_name}, the model projects that the change signal would "
            f"decrease by {abs(delta):.1f} percentage points. "
            "This projection is model-level only and should not be interpreted as "
            "a guaranteed real-world outcome."
        )


def generate_multi_scenario_outlook(
    run_fn,
    scenario_types: List[str],
    pressure_levels: List[float],
) -> Dict[str, Any]:
    """
    Run multiple scenarios and return a comparative outlook.
    Useful for showing sensitivity range.
    """
    results = {}
    for stype in scenario_types:
        results[stype] = {}
        for pressure in pressure_levels:
            try:
                res = run_fn(stype, pressure)
                results[stype][pressure] = generate_future_outlook(res, stype, pressure)
            except Exception as e:
                results[stype][pressure] = {"error": str(e)}
    return results
