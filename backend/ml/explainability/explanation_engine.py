"""
explanation_engine.py
Deterministic plain-language explanation generator for EcoTwin-XAI.

Accepts actual model outputs (probabilities, uncertainty, hotspots, Grad-CAM stats,
scenario results) and generates structured explanations in plain English.

IMPORTANT:
- All explanations are grounded in actual model outputs only.
- Land-use outlook interpretations are PATTERN-BASED INFERENCES only.
  They are NOT zoning certificates, legal advice, or government planning records.
- No environmental causes are invented.
- No future outcomes are guaranteed.
- Grad-CAM is described as an attribution method, not causal proof.
- MC Dropout uncertainty is described as model uncertainty, not ground-truth confidence.
"""

from typing import Dict, List, Optional, Any
import math


# ── Land-use pattern signatures ───────────────────────────────────────────────
# These characterize detected change patterns into practical interpretations.
# All derived purely from model outputs (change_pct, uncertainty, hotspot geometry).

PATTERN_SIGNATURES = {
    "concentrated_high_prob": {
        "trigger": lambda cp, unc, n_hs, top_area: cp > 20 and unc < 0.12 and n_hs <= 10 and top_area > 200,
        "pattern_name": "Concentrated High-Confidence Change",
        "likely_activity": "The model detected a large, spatially coherent change zone with high confidence. "
            "This pattern is frequently associated with construction, land clearing, or major infrastructure development.",
        "development_signal": "ACTIVE",
        "residential_suitability": "REVIEW REQUIRED",
        "commercial_suitability": "POSSIBLE",
        "civil_infrastructure_signal": "ELEVATED",
    },
    "widespread_moderate": {
        "trigger": lambda cp, unc, n_hs, top_area: cp > 30 and unc < 0.15 and n_hs > 10,
        "pattern_name": "Widespread Moderate Change",
        "likely_activity": "Change is spread across many separate regions. This pattern may indicate "
            "widespread agricultural activity, multiple small construction sites, or "
            "gradual land-use transitions across the area.",
        "development_signal": "MODERATE",
        "residential_suitability": "POSSIBLE",
        "commercial_suitability": "POSSIBLE",
        "civil_infrastructure_signal": "MODERATE",
    },
    "minimal_stable": {
        "trigger": lambda cp, unc, n_hs, top_area: cp < 5 and unc < 0.10,
        "pattern_name": "Minimal Change — Stable Area",
        "likely_activity": "The model detected very little change between the two observations. "
            "The area appears largely stable during this period.",
        "development_signal": "LOW",
        "residential_suitability": "FAVORABLE",
        "commercial_suitability": "FAVORABLE",
        "civil_infrastructure_signal": "LOW",
    },
    "high_uncertainty_scattered": {
        "trigger": lambda cp, unc, n_hs, top_area: unc >= 0.15 and n_hs > 5,
        "pattern_name": "Uncertain Scattered Change",
        "likely_activity": "The model detected scattered change signals with elevated uncertainty. "
            "This pattern may reflect temporary disturbances, seasonal variation, atmospheric "
            "effects, or the boundary zones of an active project.",
        "development_signal": "UNCERTAIN",
        "residential_suitability": "VERIFY FIRST",
        "commercial_suitability": "VERIFY FIRST",
        "civil_infrastructure_signal": "UNCERTAIN",
    },
    "single_large_hotspot": {
        "trigger": lambda cp, unc, n_hs, top_area: n_hs >= 1 and n_hs <= 3 and top_area > 500,
        "pattern_name": "Single Large Change Zone",
        "likely_activity": "The model identified one dominant, large change region. "
            "This is characteristic of a single major project — such as a large building complex, "
            "road corridor, water body change, or industrial site.",
        "development_signal": "HIGH",
        "residential_suitability": "REVIEW REQUIRED",
        "commercial_suitability": "REVIEW REQUIRED",
        "civil_infrastructure_signal": "HIGH",
    },
}

def _match_pattern(change_pct: float, mean_unc: float, n_hotspots: int, top_area_px: int) -> dict:
    for key, sig in PATTERN_SIGNATURES.items():
        if sig["trigger"](change_pct, mean_unc, n_hotspots, top_area_px):
            return {**sig, "pattern_key": key}
    # Default fallback
    return {
        "pattern_key": "general",
        "pattern_name": "Mixed Change Pattern",
        "likely_activity": "The model detected a mixed change pattern with no single dominant signature.",
        "development_signal": "MODERATE",
        "residential_suitability": "POSSIBLE",
        "commercial_suitability": "POSSIBLE",
        "civil_infrastructure_signal": "MODERATE",
    }


def generate_land_use_outlook(
    stats: Dict[str, Any],
    hotspots: List[Dict[str, Any]],
) -> Dict[str, Any]:
    """
    Generate a detailed, actionable land-use outlook from model change outputs.

    IMPORTANT: All outputs are AI-INFERRED PATTERN INTERPRETATIONS based on
    satellite change-detection signals. They are NOT:
      - Legal zoning assessments
      - Government planning records
      - Certified land surveys
      - Architectural or engineering advice

    Always verify with local municipal/planning authorities before making decisions.
    """
    change_pct = float(stats.get("change_pct", 0))
    mean_unc = float(stats.get("mean_uncertainty", 0))
    n_hotspots = int(stats.get("n_hotspots", len(hotspots)))
    reliable_pct = float(stats.get("reliable_change_pct", 0))

    top_area_px = hotspots[0].get("area_pixels", 0) if hotspots else 0
    top_hs = hotspots[0] if hotspots else None

    pattern = _match_pattern(change_pct, mean_unc, n_hotspots, top_area_px)

    # ── Residential use assessment ─────────────────────────────────────────
    residential = _assess_residential(change_pct, mean_unc, n_hotspots, top_hs)

    # ── Commercial / retail use assessment ────────────────────────────────
    commercial = _assess_commercial(change_pct, mean_unc, n_hotspots, top_hs)

    # ── Civil / government infrastructure signals ─────────────────────────
    civil = _assess_civil_infrastructure(change_pct, mean_unc, n_hotspots, top_hs, reliable_pct)

    # ── Agricultural / open-land use assessment ───────────────────────────
    agricultural = _assess_agricultural(change_pct, mean_unc, n_hotspots)

    # ── General development risk factors ─────────────────────────────────
    risk_factors = _assess_risk_factors(change_pct, mean_unc, n_hotspots, top_hs)

    # ── Next steps ────────────────────────────────────────────────────────
    next_steps = _generate_next_steps(
        change_pct, mean_unc, pattern, residential, commercial, civil
    )

    return {
        "pattern_name": pattern["pattern_name"],
        "likely_activity": pattern["likely_activity"],
        "development_signal": pattern["development_signal"],
        "residential": residential,
        "commercial": commercial,
        "civil_infrastructure": civil,
        "agricultural": agricultural,
        "risk_factors": risk_factors,
        "next_steps": next_steps,
        "disclaimer": (
            "AI-INFERRED PATTERN INTERPRETATION ONLY. "
            "This outlook is generated from satellite change-detection patterns. "
            "It is NOT a legal land-use assessment, zoning certificate, or planning authority decision. "
            "Always consult local municipal records, zoning laws, and qualified professionals "
            "before making construction, investment, or land-use decisions."
        ),
    }


def _assess_residential(change_pct, mean_unc, n_hotspots, top_hs) -> Dict[str, Any]:
    score = "POSSIBLE"
    observations = []
    actions = []

    if mean_unc < 0.08 and change_pct < 10:
        score = "FAVORABLE"
        observations.append("Low model uncertainty and minimal detected change suggest a relatively stable area.")
        observations.append("Stable areas often correlate with established land use and fewer active disruptions.")
        actions.append("Check local zoning records to confirm residential designation.")
        actions.append("Verify no planned infrastructure projects affect this zone via municipal planning office.")
    elif mean_unc < 0.12 and change_pct < 25:
        score = "POSSIBLE — VERIFY"
        observations.append("Moderate change detected. The area shows some spatial transformation activity.")
        observations.append("This may indicate nearby development that could affect the neighborhood character.")
        actions.append("Obtain a land-use certificate from the local municipality before purchasing or building.")
        actions.append("Check if the detected change zone overlaps with planned road or utility corridors.")
        actions.append("Consider a physical site inspection to assess current ground conditions.")
    elif change_pct >= 25 or n_hotspots > 20:
        score = "REVIEW REQUIRED"
        observations.append("Significant active spatial change detected in or near this area.")
        observations.append(
            f"With {n_hotspots} change hotspots detected, the area may be in an active "
            "development or transition phase."
        )
        actions.append("Do NOT commence construction without confirming current land-use status with authorities.")
        actions.append("Check if the site falls within a Special Economic Zone, infrastructure corridor, or clearance zone.")
        actions.append("Request a certified land-use survey before any investment.")
    else:
        score = "POSSIBLE"
        observations.append("No strong signals either for or against residential use.")
        actions.append("Verify zoning classification with local government planning office.")
        actions.append("Check building permission requirements for this area.")

    return {
        "suitability": score,
        "observations": observations,
        "recommended_actions": actions,
    }


def _assess_commercial(change_pct, mean_unc, n_hotspots, top_hs) -> Dict[str, Any]:
    score = "POSSIBLE"
    observations = []
    actions = []

    if change_pct > 20 and mean_unc < 0.12:
        score = "INVESTIGATE"
        observations.append(
            "High-confidence change detected. Active transformation in an area can indicate "
            "an emerging commercial zone, but may also mean construction risks or site instability."
        )
        observations.append(
            "Concentrated change patterns (as detected here) sometimes precede "
            "commercial development — but require verification with planning records."
        )
        actions.append("Contact the local development authority to understand the zoning of this land.")
        actions.append("If change is near road networks, check if commercial strip development is planned nearby.")
        actions.append("Consult a structural engineer before building on land showing recent major surface changes.")
        actions.append("Review environmental clearance status if near water bodies or green zones.")
    elif change_pct < 5 and mean_unc < 0.10:
        score = "FAVORABLE — STABLE AREA"
        observations.append("The area shows minimal change, suggesting an established and stable zone.")
        observations.append("Stable established areas may already have defined commercial/residential zoning.")
        actions.append("Check current zoning: stable areas may be already classified and licensed for specific use.")
        actions.append("Obtain a No-Objection Certificate (NOC) from the municipality for commercial activity.")
    else:
        score = "POSSIBLE — PENDING VERIFICATION"
        observations.append("Mixed change signals. The area's suitability for commercial use cannot be inferred from satellite data alone.")
        actions.append("Engage a local land surveyor to assess commercial suitability.")
        actions.append("Verify Floor Space Index (FSI) / Floor Area Ratio (FAR) permitted in this zone.")

    return {
        "suitability": score,
        "observations": observations,
        "recommended_actions": actions,
    }


def _assess_civil_infrastructure(change_pct, mean_unc, n_hotspots, top_hs, reliable_pct) -> Dict[str, Any]:
    signal_level = "LOW"
    signals = []
    what_to_check = []

    if change_pct > 25 and mean_unc < 0.12 and n_hotspots <= 8:
        signal_level = "ELEVATED"
        signals.append(
            "A large, spatially concentrated change zone with low uncertainty has been detected. "
            "This signature is consistent with what is observed near major civil works such as "
            "road widening, canal construction, metro/rail lines, or industrial corridor development."
        )
        area_str = (
            f"{top_hs['area_ha']:.2f} ha"
            if top_hs and top_hs.get('area_ha', 0) > 0.01
            else (str(top_hs['area_pixels']) + ' pixels' if top_hs else '? pixels')
        )
        signals.append(
            f"The top-ranked change region covers {area_str} "
            f"— an area large enough to correspond to a mid-scale infrastructure project."
        )
        what_to_check.append("Visit the local municipality / town planning office and ask for the Master Plan or Development Plan for this area.")
        what_to_check.append("Search online for any announced road, metro, expressway, or industrial project in this locality.")
        what_to_check.append("Check if this area falls under RERA-registered projects or government land acquisition notices.")
        what_to_check.append("Query the Land Acquisition Collector's office if you own land in this zone.")
    elif change_pct > 10 and n_hotspots > 5:
        signal_level = "MODERATE"
        signals.append(
            "Multiple distributed change zones detected. This may suggest incremental "
            "infrastructure improvements — such as utility upgrades, road repairs, or "
            "phased construction across the area."
        )
        what_to_check.append("Review the local ward or municipality's infrastructure improvement plan.")
        what_to_check.append("Check if any utility (water, electricity, gas) line projects are underway in this area.")
        what_to_check.append("Contact the district urban planning office for active project listings.")
    elif change_pct < 5:
        signal_level = "LOW"
        signals.append(
            "Very low change detected. No strong signature of major civil infrastructure activity "
            "in the observed period. The area appears stable."
        )
        what_to_check.append("Even in stable areas, future infrastructure plans may exist — check the city Master Plan.")
        what_to_check.append("Ask the local panchayat or municipal councillor about any planned road or utility projects.")
    else:
        signal_level = "MODERATE"
        signals.append("Moderate change signal observed. Civil infrastructure activity cannot be ruled out.")
        what_to_check.append("Check local planning office records and recent government project announcements.")

    return {
        "signal_level": signal_level,
        "signals": signals,
        "what_to_check": what_to_check,
        "important_note": (
            "EcoTwin-XAI CANNOT directly detect specific government projects, road alignments, "
            "or infrastructure types — only spatial change patterns in satellite imagery. "
            "These signals must be independently verified with official sources."
        ),
    }


def _assess_agricultural(change_pct, mean_unc, n_hotspots) -> Dict[str, Any]:
    if change_pct < 5 and mean_unc < 0.10:
        suitability = "FAVORABLE"
        notes = [
            "Minimal detected change and low uncertainty suggest the area has not undergone major surface disruption.",
            "Such areas are often suitable for continued or new agricultural use.",
        ]
    elif change_pct > 30:
        suitability = "REDUCED — ACTIVE CHANGE"
        notes = [
            "High change detected. The area may be undergoing land clearing, construction, or major soil disturbance.",
            "Agricultural use may be disrupted or incompatible with active development in this zone.",
        ]
    else:
        suitability = "POSSIBLE"
        notes = [
            "Moderate change detected. Agricultural use may be possible but depends on the nature of the change.",
            "Verify current ground conditions with a physical site visit or soil assessment.",
        ]

    return {
        "suitability": suitability,
        "notes": notes,
        "recommended_action": "Consult the local agricultural department or Tehsildar office to confirm current land classification (agricultural vs. non-agricultural).",
    }


def _assess_risk_factors(change_pct, mean_unc, n_hotspots, top_hs) -> List[Dict[str, str]]:
    risks = []

    if mean_unc > 0.15:
        risks.append({
            "factor": "High Model Uncertainty",
            "level": "HIGH",
            "description": (
                f"Model uncertainty is elevated ({mean_unc * 100:.1f}%). "
                "Predictions in high-uncertainty zones are less reliable. "
                "Do not make major decisions based solely on this analysis."
            ),
        })

    if change_pct > 30 and n_hotspots <= 5:
        risks.append({
            "factor": "Active Large-Scale Disruption",
            "level": "HIGH",
            "description": (
                "A large concentrated area of high-confidence change is detected. "
                "This may indicate active ground works — site instability, soil disturbance, "
                "or construction in progress. Avoid new construction until site conditions are verified."
            ),
        })

    if n_hotspots > 50:
        risks.append({
            "factor": "Highly Fragmented Change Pattern",
            "level": "MODERATE",
            "description": (
                f"{n_hotspots} separate change regions detected. "
                "Fragmented patterns may reflect irregular land use, boundary disputes, "
                "or piecemeal development — which can complicate future planning permissions."
            ),
        })

    if change_pct > 5 and mean_unc < 0.08 and n_hotspots >= 1:
        risks.append({
            "factor": "Potential Land-Use Transition",
            "level": "MODERATE",
            "description": (
                "The model detected confident, measurable change. The area may be in transition "
                "between land-use types. Transitioning land may have different regulatory requirements "
                "for construction, zoning reclassification, or environmental clearance."
            ),
        })

    if not risks:
        risks.append({
            "factor": "No Major Risk Signals Detected",
            "level": "LOW",
            "description": (
                "Based on the change pattern, no obvious high-risk signals are detected from the model. "
                "Standard due diligence (zoning check, site survey) is still recommended."
            ),
        })

    return risks


def _generate_next_steps(
    change_pct, mean_unc, pattern, residential, commercial, civil
) -> List[Dict[str, str]]:
    steps = []

    steps.append({
        "step": "Check Official Land Records",
        "priority": "ESSENTIAL",
        "detail": (
            "Visit your local municipal office, tehsil, or sub-registrar office and request: "
            "(1) Land-use zoning map for this survey number, "
            "(2) Current land classification (agricultural / non-agricultural), "
            "(3) Any acquisition or reservation notices for this parcel."
        ),
    })

    steps.append({
        "step": "Verify the City / District Master Plan",
        "priority": "ESSENTIAL",
        "detail": (
            "The Master Plan or Development Plan of your city/district shows future land use, "
            "road alignments, and infrastructure reservations. "
            "Download it from your state's urban development department or Smart City portal. "
            "Check if this area is marked for roads, parks, commercial zones, or residential use."
        ),
    })

    if civil["signal_level"] in ("ELEVATED", "HIGH"):
        steps.append({
            "step": "Check for Government Infrastructure Projects",
            "priority": "HIGH",
            "detail": (
                "The AI detected a change pattern consistent with large-scale activity. "
                "Before any investment: (1) Search state/national project portals for road, metro, or industrial plans, "
                "(2) Contact the District Collector's office for Land Acquisition notifications, "
                "(3) Check the National Highway Authority of India (NHAI) or State PWD for road expansion plans."
            ),
        })

    if mean_unc > 0.13:
        steps.append({
            "step": "Get a Physical Site Survey Done",
            "priority": "HIGH",
            "detail": (
                "Model uncertainty is elevated, meaning the AI's analysis is less certain. "
                "Commission a licensed land surveyor to physically demarcate and assess the land "
                "before making any purchase, construction, or lease decision."
            ),
        })

    steps.append({
        "step": "Consult a Local Property Lawyer / Urban Planner",
        "priority": "RECOMMENDED",
        "detail": (
            "For any construction (house, shop, commercial building), obtain: "
            "(1) Building Permission / Commencement Certificate from the local municipal body, "
            "(2) Environment Clearance if the project exceeds area thresholds, "
            "(3) NOC from Fire, Water, and Electricity departments as applicable."
        ),
    })

    steps.append({
        "step": "Monitor This Area With Future Satellite Observations",
        "priority": "OPTIONAL",
        "detail": (
            "EcoTwin-XAI can re-analyze the same area with imagery from a later date to track "
            "whether the detected changes continue, accelerate, or stabilize. "
            "Periodic monitoring is useful for land owners, developers, and planners."
        ),
    })

    return steps


# ── Thresholds ──────────────────────────────────────────────────────────────

CHANGE_PCT_THRESHOLDS = {
    "very_low": 5.0,
    "low": 15.0,
    "moderate": 35.0,
    "high": 60.0,
}

UNCERTAINTY_THRESHOLDS = {
    "low": 0.08,
    "moderate": 0.15,
    "high": 0.25,
}

PRIORITY_THRESHOLDS = {
    "low": 0.2,
    "moderate": 0.5,
    "high": 0.75,
}


# ── Label helpers ────────────────────────────────────────────────────────────

def _change_level(change_pct: float) -> str:
    if change_pct < CHANGE_PCT_THRESHOLDS["very_low"]:
        return "minimal"
    elif change_pct < CHANGE_PCT_THRESHOLDS["low"]:
        return "low"
    elif change_pct < CHANGE_PCT_THRESHOLDS["moderate"]:
        return "moderate"
    elif change_pct < CHANGE_PCT_THRESHOLDS["high"]:
        return "high"
    return "very high"


def _uncertainty_level(mean_uncertainty: float) -> str:
    if mean_uncertainty < UNCERTAINTY_THRESHOLDS["low"]:
        return "low"
    elif mean_uncertainty < UNCERTAINTY_THRESHOLDS["moderate"]:
        return "moderate"
    elif mean_uncertainty < UNCERTAINTY_THRESHOLDS["high"]:
        return "high"
    return "very high"


def _priority_level(priority_score: float) -> str:
    if priority_score < PRIORITY_THRESHOLDS["low"]:
        return "low"
    elif priority_score < PRIORITY_THRESHOLDS["moderate"]:
        return "moderate"
    elif priority_score < PRIORITY_THRESHOLDS["high"]:
        return "high"
    return "very high"


def _certainty_label(mean_uncertainty: float) -> str:
    level = _uncertainty_level(mean_uncertainty)
    mapping = {
        "low": "HIGH CERTAINTY",
        "moderate": "MODERATE CERTAINTY",
        "high": "HIGH UNCERTAINTY",
        "very high": "VERY HIGH UNCERTAINTY",
    }
    return mapping.get(level, "MODERATE CERTAINTY")


# ── Main explanation generator ────────────────────────────────────────────────

def generate_explanation(
    stats: Dict[str, Any],
    hotspots: List[Dict[str, Any]],
    cam_stats: Optional[Dict[str, Any]] = None,
    scenario_result: Optional[Dict[str, Any]] = None,
    selected_hotspot: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """
    Generate a complete plain-language explanation from model outputs.

    Args:
        stats: Analysis statistics (change_pct, mean_probability, mean_uncertainty, etc.)
        hotspots: List of detected hotspot dicts with priority scores
        cam_stats: Optional Grad-CAM statistics (mean, max, coverage)
        scenario_result: Optional scenario run results
        selected_hotspot: If provided, generate hotspot-specific explanation

    Returns:
        Dict with all explanation sections, all grounded in real outputs.
    """
    change_pct = float(stats.get("change_pct", 0))
    mean_prob = float(stats.get("mean_probability", 0))
    mean_unc = float(stats.get("mean_uncertainty", 0))
    reliable_pct = float(stats.get("reliable_change_pct", 0))
    uncertain_pct = float(stats.get("uncertain_pct", 0))
    n_hotspots = int(stats.get("n_hotspots", len(hotspots)))

    change_lv = _change_level(change_pct)
    unc_lv = _uncertainty_level(mean_unc)
    certainty_label = _certainty_label(mean_unc)

    explanation = {
        "what_the_model_saw": _what_the_model_saw(change_pct, change_lv, mean_prob, n_hotspots),
        "certainty_explanation": _certainty_explanation(mean_unc, unc_lv, reliable_pct, uncertain_pct),
        "certainty_label": certainty_label,
        "change_level": change_lv,
        "uncertainty_level": unc_lv,
        "why_flagged": _why_flagged(change_lv, mean_prob, n_hotspots, hotspots, cam_stats),
        "priority_explanation": _priority_explanation(hotspots, change_lv, unc_lv, reliable_pct),
        "future_outlook": _future_outlook_text(scenario_result, change_lv),
        "summary": _overall_summary(
            change_pct, change_lv, mean_prob, unc_lv, certainty_label,
            n_hotspots, hotspots, reliable_pct
        ),
    }

    if selected_hotspot:
        explanation["hotspot_explanation"] = _hotspot_explanation(selected_hotspot)

    return explanation


def _what_the_model_saw(
    change_pct: float, change_lv: str, mean_prob: float, n_hotspots: int
) -> str:
    parts = [
        f"The model detected a {change_lv} level of spatial difference "
        f"between the before and after observations, "
        f"affecting approximately {change_pct:.1f}% of the analyzed area."
    ]

    if mean_prob > 0.6:
        parts.append(
            f"The mean change probability across predicted change pixels is "
            f"{mean_prob * 100:.1f}%, indicating a relatively strong change signal."
        )
    elif mean_prob > 0.35:
        parts.append(
            f"The mean change probability is {mean_prob * 100:.1f}%, "
            f"indicating a moderate overall change signal."
        )
    else:
        parts.append(
            f"The mean change probability is {mean_prob * 100:.1f}%, "
            f"indicating a weaker or more uncertain change signal."
        )

    if n_hotspots > 0:
        parts.append(
            f"The model identified {n_hotspots} spatially connected "
            f"region{'s' if n_hotspots != 1 else ''} of concentrated change."
        )
    else:
        parts.append(
            "No spatially connected change regions were identified above the minimum size threshold."
        )

    return " ".join(parts)


def _certainty_explanation(
    mean_unc: float, unc_lv: str, reliable_pct: float, uncertain_pct: float
) -> Dict[str, str]:
    if unc_lv == "low":
        headline = "The model produced consistent and stable predictions across this analysis."
        detail = (
            f"Model uncertainty is low (mean std: {mean_unc * 100:.2f}%). "
            f"Approximately {reliable_pct:.1f}% of detected change is classified as reliable "
            f"(below the uncertainty threshold). "
            "This indicates the model is relatively confident in its predictions."
        )
    elif unc_lv == "moderate":
        headline = "The model detected a change pattern, but some uncertainty remains."
        detail = (
            f"Model uncertainty is moderate (mean std: {mean_unc * 100:.2f}%). "
            f"About {uncertain_pct:.1f}% of pixels show elevated uncertainty. "
            "Consider reviewing uncertain regions more carefully before making decisions."
        )
    elif unc_lv == "high":
        headline = "The model is uncertain across much of this analysis."
        detail = (
            f"Model uncertainty is high (mean std: {mean_unc * 100:.2f}%). "
            f"Approximately {uncertain_pct:.1f}% of pixels fall above the uncertainty threshold. "
            "This may indicate complex image patterns, atmospheric effects, or ambiguous spatial differences. "
            "Additional imagery or field verification is recommended."
        )
    else:
        headline = "The model is highly uncertain. Results should be interpreted with significant caution."
        detail = (
            f"Model uncertainty is very high (mean std: {mean_unc * 100:.2f}%). "
            f"A large proportion of predictions ({uncertain_pct:.1f}%) exceed the uncertainty threshold. "
            "The reliability of change detection is substantially reduced under these conditions."
        )

    return {
        "headline": headline,
        "detail": detail,
        "disclaimer": (
            "Model uncertainty is estimated using multiple stochastic inference passes "
            "(MC Dropout). This is a model-level uncertainty estimate, not a ground-truth "
            "measure of prediction correctness."
        ),
    }


def _why_flagged(
    change_lv: str,
    mean_prob: float,
    n_hotspots: int,
    hotspots: List[Dict],
    cam_stats: Optional[Dict],
) -> List[str]:
    reasons = []

    # Reason 1: change signal
    reasons.append(
        f"The model identified a strong spatial difference between the before and after "
        f"observations. The predicted change level is {change_lv} "
        f"({mean_prob * 100:.1f}% mean change probability)."
    )

    # Reason 2: spatial concentration
    if n_hotspots > 0 and hotspots:
        top = hotspots[0]
        area_info = (
            f"{top['area_ha']:.2f} ha" if top.get("area_ha", 0) > 0.01
            else f"{top['area_pixels']} pixels"
        )
        reasons.append(
            f"The detected change is spatially concentrated in {n_hotspots} "
            f"connected region{'s' if n_hotspots != 1 else ''}. "
            f"The largest affected area covers {area_info}."
        )
    else:
        reasons.append(
            "The detected change does not form large spatially connected regions — "
            "changes appear as smaller or scattered detections."
        )

    # Reason 3: Grad-CAM
    if cam_stats:
        cam_coverage = cam_stats.get("coverage_above_threshold", None)
        cam_max = cam_stats.get("max_activation", None)
        if cam_coverage is not None and cam_max is not None:
            reasons.append(
                f"The AI explanation map (Grad-CAM) highlights image regions that "
                f"contributed most strongly to the model prediction. "
                f"Approximately {cam_coverage * 100:.1f}% of the image has notable "
                f"attribution values, with a peak activation of {cam_max:.3f}. "
                "Note: Grad-CAM is an attribution method — it shows where the model "
                "focused, not why real-world change occurred."
            )
    else:
        reasons.append(
            "The AI explanation map highlights the image regions that contributed "
            "most strongly to the model's change prediction. "
            "These highlighted regions should not be interpreted as proof of "
            "any specific environmental cause."
        )

    return reasons


def _priority_explanation(
    hotspots: List[Dict],
    change_lv: str,
    unc_lv: str,
    reliable_pct: float,
) -> Dict[str, Any]:
    if not hotspots:
        return {
            "level": "not applicable",
            "headline": "No hotspots detected above the minimum area threshold.",
            "factors": [],
            "disclaimer": "MODEL-DERIVED PRIORITY — not an objectively optimal ecological score.",
        }

    top_hs = hotspots[0]
    priority_score = top_hs.get("priority_score", 0)
    priority_lv = _priority_level(priority_score)
    mean_prob_hs = top_hs.get("mean_change_probability", 0)
    mean_unc_hs = top_hs.get("mean_uncertainty", 0)
    area_ha = top_hs.get("area_ha", 0)

    factors = []

    if mean_prob_hs > 0.5:
        factors.append(f"Strong predicted change signal ({mean_prob_hs * 100:.1f}% mean probability)")
    elif mean_prob_hs > 0.3:
        factors.append(f"Moderate predicted change signal ({mean_prob_hs * 100:.1f}% mean probability)")

    if area_ha > 0.1:
        factors.append(f"Large contiguous affected region ({area_ha:.2f} ha)")
    elif top_hs.get("area_pixels", 0) > 50:
        factors.append(f"Moderately sized change region ({top_hs.get('area_pixels')} pixels)")

    if mean_unc_hs < UNCERTAINTY_THRESHOLDS["low"]:
        factors.append(f"Low model uncertainty ({mean_unc_hs * 100:.2f}% std)")
    elif mean_unc_hs < UNCERTAINTY_THRESHOLDS["moderate"]:
        factors.append(f"Moderate model uncertainty ({mean_unc_hs * 100:.2f}% std)")
    else:
        factors.append(f"Elevated model uncertainty ({mean_unc_hs * 100:.2f}% std) — reduces priority")

    if reliable_pct > 20:
        factors.append(f"High proportion of reliable-change pixels ({reliable_pct:.1f}%)")

    headline_map = {
        "low": "The model-derived priority for the top hotspot is low.",
        "moderate": "The model-derived priority for the top hotspot is moderate.",
        "high": "The model-derived priority for the top hotspot is high.",
        "very high": "The model-derived priority for the top hotspot is very high.",
    }

    return {
        "level": priority_lv,
        "score": round(priority_score, 4),
        "headline": headline_map.get(priority_lv, ""),
        "factors": factors,
        "interpretation": (
            f"The model identifies the top-ranked region as a {priority_lv}-priority area "
            f"for further inspection based on its predicted change characteristics."
        ),
        "disclaimer": (
            "MODEL-DERIVED CHANGE PRIORITY — computed from change probability, "
            "spatial extent, and model uncertainty. Not an objectively optimal "
            "ecological or conservation priority score."
        ),
    }


def _future_outlook_text(
    scenario_result: Optional[Dict], change_lv: str
) -> Dict[str, str]:
    if not scenario_result:
        return {
            "available": "false",
            "headline": "No scenario has been run yet.",
            "detail": (
                "Use the Scenario Explorer to simulate how the model's predictions "
                "change under different sensitivity assumptions."
            ),
            "disclaimer": (
                "Future outlooks are model-level projections based on controlled "
                "sensitivity assumptions. They are not validated long-term forecasts."
            ),
        }

    delta = float(scenario_result.get("delta_change_pct", 0))
    baseline = float(scenario_result.get("baseline_change_pct", 0))
    scenario = float(scenario_result.get("scenario_change_pct", 0))
    pct_increased = float(scenario_result.get("difference_stats", {}).get("pct_increased", 0))
    pct_decreased = float(scenario_result.get("difference_stats", {}).get("pct_decreased", 0))

    if abs(delta) < 1.0:
        direction = "remains similar"
        direction_detail = "The model prediction changes minimally under this scenario."
    elif delta > 0:
        direction = "increases"
        direction_detail = (
            f"Under this scenario, the model predicts a {delta:.1f} percentage point "
            f"increase in change signal. {pct_increased:.1f}% of pixels show increased "
            f"predicted change."
        )
    else:
        direction = "decreases"
        direction_detail = (
            f"Under this scenario, the model predicts a {abs(delta):.1f} percentage point "
            f"decrease in change signal. {pct_decreased:.1f}% of pixels show decreased "
            f"predicted change."
        )

    return {
        "available": "true",
        "headline": (
            f"Under the selected model sensitivity scenario, "
            f"the predicted change signal {direction}."
        ),
        "detail": direction_detail,
        "baseline_pct": baseline,
        "scenario_pct": scenario,
        "delta_pct": delta,
        "disclaimer": (
            "This is a MODEL-DERIVED FUTURE CHANGE OUTLOOK based on controlled "
            "sensitivity assumptions. It is not a validated forecast of actual "
            "future environmental change. The underlying model is a binary "
            "change-detection model trained on OSCD100 — not a long-term forecasting model."
        ),
    }


def _overall_summary(
    change_pct: float,
    change_lv: str,
    mean_prob: float,
    unc_lv: str,
    certainty_label: str,
    n_hotspots: int,
    hotspots: List[Dict],
    reliable_pct: float,
) -> Dict[str, str]:
    priority_lv = "not applicable"
    if hotspots:
        priority_lv = _priority_level(hotspots[0].get("priority_score", 0))

    return {
        "what_the_model_saw": (
            f"The before and after images show a {change_lv} measurable spatial difference "
            f"concentrated in the highlighted regions ({change_pct:.1f}% of the area)."
        ),
        "why_flagged": (
            f"The model assigned a {change_lv} change probability "
            f"({mean_prob * 100:.1f}% mean) to these regions, and the AI explanation map "
            f"highlights corresponding image areas that contributed strongly to the prediction."
        ),
        "how_certain": (
            f"Model uncertainty is {unc_lv} ({certainty_label}). "
            f"{reliable_pct:.1f}% of detected change is classified as reliable."
        ),
        "why_matters": (
            f"The model-derived priority is {priority_lv} based on change strength, "
            f"spatial extent, and uncertainty."
        ),
        "what_next": _quick_recommendation(change_lv, unc_lv, n_hotspots, hotspots),
    }


def _quick_recommendation(
    change_lv: str, unc_lv: str, n_hotspots: int, hotspots: List[Dict]
) -> str:
    if unc_lv in ("high", "very high"):
        return (
            "Consider obtaining additional or higher-quality imagery before making decisions, "
            "as model uncertainty is elevated."
        )
    if change_lv in ("high", "very high") and n_hotspots > 0 and unc_lv == "low":
        return (
            "Consider prioritizing the detected hotspots for closer inspection or field "
            "verification — the model detected a strong and spatially consistent change signal "
            "with low uncertainty."
        )
    if change_lv == "minimal":
        return (
            "The model detected minimal change. Monitor over time with additional imagery "
            "if gradual change is a concern."
        )
    return (
        "Review the detected change regions against available ancillary information. "
        "Consider field verification for the highest-priority hotspot."
    )


def _hotspot_explanation(hotspot: Dict) -> Dict[str, Any]:
    """Generate detailed explanation for a single selected hotspot."""
    mean_prob = hotspot.get("mean_change_probability", 0)
    mean_unc = hotspot.get("mean_uncertainty", 0)
    area_ha = hotspot.get("area_ha", 0)
    area_px = hotspot.get("area_pixels", 0)
    priority = hotspot.get("priority_score", 0)
    rank = hotspot.get("rank", 1)

    priority_lv = _priority_level(priority)
    unc_lv = _uncertainty_level(mean_unc)

    change_signal = (
        "High" if mean_prob > 0.6 else
        "Moderate" if mean_prob > 0.35 else
        "Low"
    )

    spatial_consistency = (
        "High" if area_px > 100 else
        "Moderate" if area_px > 30 else
        "Low"
    )

    area_desc = f"{area_ha:.2f} ha" if area_ha > 0.01 else f"{area_px} pixels"

    why_flagged = [
        f"The model identified a strong spatial difference in this region "
        f"({mean_prob * 100:.1f}% mean change probability)."
    ]

    if area_px > 50:
        why_flagged.append(
            f"The change forms a spatially connected area ({area_desc}), "
            "rather than appearing as isolated individual pixels."
        )

    if unc_lv == "low":
        why_flagged.append(
            f"Model uncertainty in this hotspot is LOW ({mean_unc * 100:.2f}% std), "
            "suggesting the model is relatively confident in this detection."
        )
    elif unc_lv == "moderate":
        why_flagged.append(
            f"Model uncertainty is moderate ({mean_unc * 100:.2f}% std). "
            "The detection is plausible but warrants careful review."
        )
    else:
        why_flagged.append(
            f"Model uncertainty is HIGH ({mean_unc * 100:.2f}% std). "
            "This detection should be treated with additional caution."
        )

    return {
        "hotspot_id": hotspot.get("id"),
        "rank": rank,
        "change_signal": change_signal,
        "uncertainty_level": unc_lv.upper(),
        "spatial_consistency": spatial_consistency,
        "area": area_desc,
        "priority_level": priority_lv.upper(),
        "priority_score": round(priority, 4),
        "why_flagged": why_flagged,
        "gradcam_note": (
            "The AI explanation map highlights image regions that contributed most strongly "
            "to the model's prediction in this area. This is an attribution visualization — "
            "it does not prove a specific environmental cause."
        ),
        "reliability_note": (
            f"Model uncertainty in this hotspot: {mean_unc * 100:.2f}% (std). "
            f"Reliability factor: {hotspot.get('reliability_factor', 1 - mean_unc):.3f}."
        ),
    }
