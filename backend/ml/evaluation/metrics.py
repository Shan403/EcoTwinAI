"""
metrics.py
Change detection evaluation metrics: Precision, Recall, F1, IoU, Dice, Accuracy.
All computed from raw predictions (probabilities) and binary labels.
"""
import numpy as np
from typing import Dict, Optional


def compute_metrics(
    probs: np.ndarray,
    labels: np.ndarray,
    threshold: float = 0.5,
    eps: float = 1e-7,
) -> Dict[str, float]:
    """
    Compute all change detection metrics.

    Args:
        probs: Probability map, shape [N, H, W] or [H, W], values in [0,1]
        labels: Binary label map, same shape, values in {0, 1}
        threshold: Decision threshold
        eps: Smoothing factor

    Returns:
        Dict with precision, recall, f1, iou, dice, accuracy
    """
    preds = (probs >= threshold).astype(np.float32)
    labels = labels.astype(np.float32)

    tp = float((preds * labels).sum())
    fp = float((preds * (1 - labels)).sum())
    fn = float(((1 - preds) * labels).sum())
    tn = float(((1 - preds) * (1 - labels)).sum())

    precision = tp / (tp + fp + eps)
    recall = tp / (tp + fn + eps)
    f1 = 2 * precision * recall / (precision + recall + eps)
    iou = tp / (tp + fp + fn + eps)
    dice = 2 * tp / (2 * tp + fp + fn + eps)
    accuracy = (tp + tn) / (tp + tn + fp + fn + eps)

    return {
        "precision": float(precision),
        "recall": float(recall),
        "f1": float(f1),
        "iou": float(iou),
        "dice": float(dice),
        "accuracy": float(accuracy),
        "tp": int(tp),
        "fp": int(fp),
        "fn": int(fn),
        "tn": int(tn),
        "threshold": float(threshold),
    }


def optimize_threshold(
    probs_list: list,
    labels_list: list,
    start: float = 0.10,
    end: float = 0.90,
    step: float = 0.01,
    metric: str = "f1",
) -> Dict:
    """
    Grid search for optimal classification threshold using validation data ONLY.

    Args:
        probs_list: List of probability arrays (one per sample)
        labels_list: List of label arrays (one per sample)
        start, end, step: Threshold search range
        metric: Metric to maximize ('f1' or 'iou')

    Returns:
        Dict with best_threshold, best_metric_value, all_results
    """
    import numpy as np

    all_probs = np.concatenate([p.ravel() for p in probs_list])
    all_labels = np.concatenate([l.ravel() for l in labels_list])

    thresholds = np.arange(start, end + step / 2, step)
    results = []
    best_val = -1.0
    best_thresh = 0.5

    for t in thresholds:
        m = compute_metrics(all_probs, all_labels, threshold=float(t))
        results.append({"threshold": float(t), **m})
        if m[metric] > best_val:
            best_val = m[metric]
            best_thresh = float(t)

    print(f"[Threshold] Best {metric}={best_val:.4f} at threshold={best_thresh:.2f}")
    return {
        "best_threshold": best_thresh,
        f"best_{metric}": best_val,
        "search_range": [start, end, step],
        "metric_used": metric,
        "all_results": results,
    }


def compute_batch_metrics(
    probs: np.ndarray,
    labels: np.ndarray,
    threshold: float = 0.5,
) -> Dict[str, float]:
    """Compute metrics on a batch, averaging across samples."""
    if probs.ndim == 4:  # [B, 1, H, W]
        probs = probs[:, 0, :, :]
        labels = labels[:, 0, :, :]
    metrics_list = []
    for p, l in zip(probs, labels):
        metrics_list.append(compute_metrics(p, l, threshold))
    # Average
    avg = {}
    for key in ["precision", "recall", "f1", "iou", "dice", "accuracy"]:
        avg[key] = float(np.mean([m[key] for m in metrics_list]))
    return avg
