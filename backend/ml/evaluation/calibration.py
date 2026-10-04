"""
calibration.py
Probability calibration evaluation: Brier Score, ECE, reliability diagram.

All calibration parameters MUST be estimated from validation data only.
Never use test labels for calibration.
"""
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import json
import os
from typing import Dict, Tuple, Optional


def compute_brier_score(probs: np.ndarray, labels: np.ndarray) -> float:
    """
    Brier Score = mean squared error between probabilities and labels.
    Lower is better. Perfect calibration = 0.
    """
    return float(np.mean((probs.ravel() - labels.ravel()) ** 2))


def compute_ece(
    probs: np.ndarray,
    labels: np.ndarray,
    n_bins: int = 10,
) -> Tuple[float, list]:
    """
    Expected Calibration Error (ECE).
    Measures the weighted average absolute difference between predicted
    confidence and actual accuracy across probability bins.

    Args:
        probs: Probability predictions in [0, 1]
        labels: Binary labels in {0, 1}
        n_bins: Number of calibration bins

    Returns:
        ece: scalar ECE value
        bins: list of bin stats for reliability diagram
    """
    probs_flat = probs.ravel()
    labels_flat = labels.ravel()

    bin_edges = np.linspace(0, 1, n_bins + 1)
    bins = []
    ece = 0.0
    total = len(probs_flat)

    for i in range(n_bins):
        lo, hi = bin_edges[i], bin_edges[i + 1]
        mask = (probs_flat >= lo) & (probs_flat < hi)
        if i == n_bins - 1:
            mask = (probs_flat >= lo) & (probs_flat <= hi)

        if mask.sum() == 0:
            bins.append({
                "bin": [float(lo), float(hi)],
                "n_samples": 0,
                "mean_confidence": float((lo + hi) / 2),
                "accuracy": 0.0,
                "fraction": 0.0,
            })
            continue

        conf = probs_flat[mask].mean()
        acc = labels_flat[mask].mean()
        frac = mask.sum() / total
        ece += frac * abs(conf - acc)
        bins.append({
            "bin": [float(lo), float(hi)],
            "n_samples": int(mask.sum()),
            "mean_confidence": float(conf),
            "accuracy": float(acc),
            "fraction": float(frac),
        })

    return float(ece), bins


def plot_reliability_diagram(
    bins: list,
    brier: float,
    ece: float,
    save_path: str,
    title: str = "Reliability Diagram (Validation Set)",
):
    """
    Plot reliability diagram (calibration curve).
    Perfect calibration follows the diagonal y=x.
    """
    valid_bins = [b for b in bins if b["n_samples"] > 0]
    confidences = [b["mean_confidence"] for b in valid_bins]
    accuracies = [b["accuracy"] for b in valid_bins]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5))
    fig.suptitle(title, fontsize=12)

    # Reliability diagram
    ax1.plot([0, 1], [0, 1], "k--", label="Perfect calibration")
    ax1.bar(confidences, accuracies, width=0.08, alpha=0.7, color="#3498db", edgecolor="black",
            label=f"ECE={ece:.4f}")
    ax1.plot(confidences, accuracies, "ro-", markersize=4)
    ax1.set_xlabel("Mean Predicted Confidence")
    ax1.set_ylabel("Fraction of Positives (Accuracy)")
    ax1.set_title("Reliability Diagram")
    ax1.legend(fontsize=9)
    ax1.set_xlim(0, 1)
    ax1.set_ylim(0, 1)
    ax1.grid(alpha=0.3)
    ax1.text(0.05, 0.95, f"Brier Score: {brier:.4f}", transform=ax1.transAxes,
             fontsize=10, verticalalignment="top",
             bbox=dict(boxstyle="round", facecolor="wheat", alpha=0.5))

    # Confidence histogram
    all_confs = [b["mean_confidence"] for b in bins for _ in range(b["n_samples"])]
    ax2.hist(all_confs, bins=20, color="#2ecc71", edgecolor="black", alpha=0.7)
    ax2.set_xlabel("Predicted Confidence")
    ax2.set_ylabel("Count")
    ax2.set_title("Confidence Distribution")
    ax2.grid(alpha=0.3)

    plt.tight_layout()
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    plt.savefig(save_path, dpi=100, bbox_inches="tight")
    plt.close()
    print(f"[Calibration] Reliability diagram saved: {save_path}")


def run_calibration_analysis(
    probs: np.ndarray,
    labels: np.ndarray,
    results_dir: str,
    figures_dir: str,
    split: str = "validation",
) -> Dict:
    """
    Full calibration analysis: Brier Score + ECE + reliability diagram.

    Args:
        probs: Probability array [N, H, W] or [N] (validation set)
        labels: Label array, same shape (validation set)
        results_dir: Where to save calibration.json
        figures_dir: Where to save reliability_diagram.png
        split: Which split was used (should be 'validation')

    Returns:
        Dict with calibration results
    """
    assert split == "validation", (
        "Calibration MUST be computed on validation data only. "
        "Never use test labels for calibration."
    )

    probs_flat = probs.ravel().astype(np.float64)
    labels_flat = labels.ravel().astype(np.float64)

    brier = compute_brier_score(probs_flat, labels_flat)
    ece, bins = compute_ece(probs_flat, labels_flat, n_bins=10)

    print(f"[Calibration] Brier Score: {brier:.4f}")
    print(f"[Calibration] ECE: {ece:.4f}")

    # Save calibration results
    result = {
        "split": split,
        "n_samples": int(len(probs_flat)),
        "brier_score": brier,
        "ece": ece,
        "n_bins": 10,
        "bins": bins,
        "note": "All calibration computed on validation set only.",
    }
    os.makedirs(results_dir, exist_ok=True)
    with open(os.path.join(results_dir, "calibration.json"), "w") as f:
        json.dump(result, f, indent=2)

    # Plot
    diagram_path = os.path.join(figures_dir, "reliability_diagram.png")
    plot_reliability_diagram(bins, brier, ece, diagram_path)

    return result
