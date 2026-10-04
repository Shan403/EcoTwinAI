"""
recommendation_engine.py
Transparent rule-based recommendation engine for EcoTwin-XAI.

All recommendations are generated from actual model outputs using explicit rules.
Every recommendation includes:
- recommendation: the suggested action
- reason: why it was generated
- supporting_metrics: the actual model values that triggered it

IMPORTANT:
- No ecological outcomes are claimed that the model cannot establish.
- Recommendations are decision-support suggestions, not mandatory instructions.
- No environmental causes are invented.
"""

from typing import Dict, List, Any, Optional


# ── Threshold constants ────────────────────────────────────────────────────────

HIGH_PROB_THRESHOLD = 0.55
MODERATE_PROB_THRESHOLD = 0.35

LOW_UNCERTAINTY_THRESHOLD = 0.08
MODERATE_UNCERTAINTY_THRESHOLD = 0.15
HIGH_UNCERTAINTY_THRESHOLD = 0.22

LARGE_HOTSPOT_HA = 0.5
LARGE_HOTSPOT_PX = 100
SMALL_HOTSPOT_PX = 25

HIGH_CHANGE_PCT = 30.0
MODERATE_CHANGE_PCT = 10.0
LOW_CHANGE_PCT = 3.0


# ── Recommendation builder ────────────────────────────────────────────────────

class Recommendation:
    """Single recommendation with reason and supporting metrics."""
    def __init__(
        self,
        action: str,
        reason: str,
        supporting_metrics: Dict[str, Any],
        priority: str = "medium",  # low | medium | high
    ):
        self.action = action
        self.reason = reason
        self.supporting_metrics = supporting_metrics
        self.priority = priority

    def to_dict(self) -> Dict[str, Any]:
        return {
            "recommendation": self.action,
            "why": self.reason,
            "supporting_metrics": self.supporting_metrics,
            "priority": self.priority,
        }


# ── Main recommendation engine ────────────────────────────────────────────────

def generate_recommendations(
    stats: Dict[str, Any],
    hotspots: List[Dict[str, Any]],
    scenario_result: Optional[Dict[str, Any]] = None,
) -> List[Dict[str, Any]]:
    """
    Generate a list of evidence-based recommendations from model outputs.

    Args:
        stats: Analysis statistics dict
        hotspots: List of hotspot dicts sorted by priority
        scenario_result: Optional scenario run results

    Returns:
        List of recommendation dicts, each with action, why, and supporting_metrics.
    """
    recommendations: List[Recommendation] = []

    change_pct = float(stats.get("change_pct", 0))
    mean_prob = float(stats.get("mean_probability", 0))
    mean_unc = float(stats.get("mean_uncertainty", 0))
    reliable_pct = float(stats.get("reliable_change_pct", 0))
    uncertain_pct = float(stats.get("uncertain_pct", 0))
    n_hotspots = int(stats.get("n_hotspots", len(hotspots)))

    # --- Rule 1: High uncertainty → get more imagery ---
    if mean_unc >= HIGH_UNCERTAINTY_THRESHOLD:
        recommendations.append(Recommendation(
            action=(
                "Consider obtaining additional or higher-quality imagery before making "
                "decisions based on this analysis."
            ),
            reason=(
                "Model uncertainty is high across the analyzed area. High uncertainty "
                "indicates the model's predictions are less stable and may be less reliable."
            ),
            supporting_metrics={
                "mean_uncertainty": round(mean_unc * 100, 2),
                "uncertain_pixels_pct": round(uncertain_pct, 1),
                "threshold_used": f">{HIGH_UNCERTAINTY_THRESHOLD * 100:.0f}% std",
            },
            priority="high",
        ))

    # --- Rule 2: High change + low uncertainty + large hotspot → field verification ---
    top_hs = hotspots[0] if hotspots else None
    if (
        top_hs is not None
        and mean_prob >= HIGH_PROB_THRESHOLD
        and mean_unc < LOW_UNCERTAINTY_THRESHOLD
        and top_hs.get("area_pixels", 0) >= LARGE_HOTSPOT_PX
    ):
        area_info = (
            f"{top_hs['area_ha']:.2f} ha" if top_hs.get("area_ha", 0) > 0.01
            else f"{top_hs['area_pixels']} pixels"
        )
        recommendations.append(Recommendation(
            action=(
                "Consider prioritizing the top-ranked change region for closer inspection "
                "or field verification."
            ),
            reason=(
                "The model detected a strong and spatially consistent change signal with "
                "relatively low uncertainty. This combination produces a high model-derived "
                "priority score and warrants verification."
            ),
            supporting_metrics={
                "mean_change_probability": f"{mean_prob * 100:.1f}%",
                "mean_uncertainty": f"{mean_unc * 100:.2f}%",
                "hotspot_area": area_info,
                "hotspot_rank": top_hs.get("rank", 1),
                "priority_score": top_hs.get("priority_score", 0),
            },
            priority="high",
        ))

    # --- Rule 3: Large contiguous single hotspot → review as single zone ---
    if (
        n_hotspots == 1
        and top_hs is not None
        and top_hs.get("area_pixels", 0) >= LARGE_HOTSPOT_PX
    ):
        recommendations.append(Recommendation(
            action=(
                "Review this area as a single spatially connected change zone rather "
                "than isolated detections."
            ),
            reason=(
                "The model detected change forming one large spatially connected region. "
                "Treating it as a unified zone may be more appropriate than reviewing "
                "individual pixels separately."
            ),
            supporting_metrics={
                "n_hotspots": n_hotspots,
                "hotspot_area_pixels": top_hs.get("area_pixels"),
                "hotspot_area_ha": top_hs.get("area_ha"),
            },
            priority="medium",
        ))

    # --- Rule 4: Many small isolated hotspots → manual review before treating as meaningful ---
    elif n_hotspots > 5 and top_hs is not None and top_hs.get("area_pixels", 0) < SMALL_HOTSPOT_PX:
        recommendations.append(Recommendation(
            action=(
                "Review each small detected region individually before treating them "
                "as meaningful change events."
            ),
            reason=(
                "The model detected many small, isolated change regions. Small isolated "
                "detections may represent noise, boundary effects, or minor spectral "
                "differences rather than significant real-world change."
            ),
            supporting_metrics={
                "n_hotspots": n_hotspots,
                "max_hotspot_pixels": top_hs.get("area_pixels"),
                "small_hotspot_threshold_px": SMALL_HOTSPOT_PX,
            },
            priority="medium",
        ))

    # --- Rule 5: High model-derived priority on top hotspot → monitor ---
    if top_hs is not None and top_hs.get("priority_score", 0) >= 0.5:
        recommendations.append(Recommendation(
            action=(
                "Consider prioritizing the top-ranked hotspot region for monitoring "
                "and further assessment."
            ),
            reason=(
                "The model-derived priority score for the top hotspot is high, "
                "reflecting a combination of strong predicted change signal, "
                "relatively large spatial extent, and low uncertainty."
            ),
            supporting_metrics={
                "priority_score": top_hs.get("priority_score"),
                "priority_components": top_hs.get("priority_components", {}),
                "hotspot_rank": top_hs.get("rank"),
            },
            priority="high",
        ))

    # --- Rule 6: Minimal change detected ---
    if change_pct < LOW_CHANGE_PCT:
        recommendations.append(Recommendation(
            action=(
                "Continue monitoring over time. The model detected minimal change in "
                "the current image pair."
            ),
            reason=(
                f"Predicted change affects only {change_pct:.1f}% of the analyzed area. "
                "Monitor with subsequent imagery if gradual or cumulative change is a concern."
            ),
            supporting_metrics={
                "change_pct": round(change_pct, 2),
                "n_hotspots": n_hotspots,
            },
            priority="low",
        ))

    # --- Rule 7: Scenario shows significant increase ---
    if scenario_result:
        delta = float(scenario_result.get("delta_change_pct", 0))
        if delta >= 5.0:
            recommendations.append(Recommendation(
                action=(
                    "Evaluate the area under the selected scenario — the model predicts "
                    "a substantially increased change signal under altered conditions."
                ),
                reason=(
                    f"The scenario run produced a {delta:.1f} percentage point increase "
                    f"in predicted change. This sensitivity may warrant additional "
                    "monitoring planning."
                ),
                supporting_metrics={
                    "baseline_change_pct": scenario_result.get("baseline_change_pct"),
                    "scenario_change_pct": scenario_result.get("scenario_change_pct"),
                    "delta_change_pct": round(delta, 2),
                    "scenario_type": scenario_result.get("scenario_type"),
                },
                priority="medium",
            ))

    # --- Rule 8: Moderate change, moderate uncertainty → cautious approach ---
    if (
        MODERATE_CHANGE_PCT <= change_pct < HIGH_CHANGE_PCT
        and MODERATE_UNCERTAINTY_THRESHOLD <= mean_unc < HIGH_UNCERTAINTY_THRESHOLD
        and not recommendations  # only if no higher-priority recs yet
    ):
        recommendations.append(Recommendation(
            action=(
                "Approach results with moderate caution. Consider supplementing with "
                "ancillary data sources or additional observations."
            ),
            reason=(
                f"The model detected a moderate level of change ({change_pct:.1f}%) with "
                f"moderate uncertainty ({mean_unc * 100:.2f}% std). Results are plausible "
                "but not highly reliable without corroborating information."
            ),
            supporting_metrics={
                "change_pct": round(change_pct, 2),
                "mean_uncertainty": round(mean_unc * 100, 2),
                "reliable_change_pct": round(reliable_pct, 1),
            },
            priority="medium",
        ))

    # Deduplicate and sort by priority
    seen_actions = set()
    unique_recs = []
    for rec in recommendations:
        key = rec.action[:60]
        if key not in seen_actions:
            seen_actions.add(key)
            unique_recs.append(rec)

    priority_order = {"high": 0, "medium": 1, "low": 2}
    unique_recs.sort(key=lambda r: priority_order.get(r.priority, 1))

    return [r.to_dict() for r in unique_recs]
