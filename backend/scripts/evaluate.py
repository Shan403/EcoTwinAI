"""
evaluate.py
Final test-set evaluation for EcoTwin-XAI.

RULES:
- Only run AFTER training is complete and configuration is frozen
- Uses the threshold from experiments/results/threshold.json (val-optimized)
- Never tunes thresholds using test data
- Generates final_metrics.json, calibration results, error analysis figures

Run: python backend/scripts/evaluate.py [--split test]
"""
import sys
import os
PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
sys.path.insert(0, os.path.join(PROJECT_ROOT, "backend"))
sys.path.insert(0, PROJECT_ROOT)

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
if hasattr(sys.stderr, "reconfigure"):
    sys.stderr.reconfigure(encoding="utf-8", errors="replace")

import json
import argparse
import datetime
import numpy as np
import torch
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from torch.utils.data import DataLoader

from ml.datasets.oscd_dataset import OSCDDataset, load_split_indices
from ml.datasets.normalization import load_normalization_stats
from ml.models.siamese_unet import build_model
from ml.evaluation.metrics import compute_metrics
from ml.evaluation.calibration import run_calibration_analysis

RESULTS_DIR = os.path.join(PROJECT_ROOT, "experiments", "results")
FIGS_DIR = os.path.join(PROJECT_ROOT, "experiments", "figures")
CKPT_DIR = os.path.join(PROJECT_ROOT, "experiments", "checkpoints")
DATA_ROOT = os.path.join(PROJECT_ROOT, "data", "oscd100")
ERROR_DIR = os.path.join(FIGS_DIR, "error_analysis")
os.makedirs(FIGS_DIR, exist_ok=True)
os.makedirs(ERROR_DIR, exist_ok=True)


def load_config():
    config_path = os.path.join(CKPT_DIR, "model_config.json")
    if not os.path.exists(config_path):
        raise FileNotFoundError(f"model_config.json not found. Run train.py first.")
    with open(config_path) as f:
        return json.load(f)


def load_threshold():
    thresh_path = os.path.join(RESULTS_DIR, "threshold.json")
    if not os.path.exists(thresh_path):
        print("[Eval] WARNING: threshold.json not found. Using 0.5.")
        return 0.5
    with open(thresh_path) as f:
        d = json.load(f)
    t = d.get("best_threshold", 0.5)
    print(f"[Eval] Using frozen val-optimized threshold: {t:.3f}")
    return t


def generate_training_curves(history: list):
    """Plot training and validation loss/F1 curves."""
    epochs = [h["epoch"] for h in history]
    train_loss = [h["train_loss"] for h in history]
    val_loss = [h["val_loss"] for h in history]
    train_f1 = [h["train_f1"] for h in history]
    val_f1 = [h["val_f1"] for h in history]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4))
    fig.suptitle("Training Curves", fontsize=12)

    ax1.plot(epochs, train_loss, "b-", label="Train Loss", linewidth=1.5)
    ax1.plot(epochs, val_loss, "r-", label="Val Loss", linewidth=1.5)
    ax1.set_xlabel("Epoch"); ax1.set_ylabel("Loss"); ax1.set_title("Loss")
    ax1.legend(); ax1.grid(alpha=0.3)

    ax2.plot(epochs, train_f1, "b-", label="Train F1", linewidth=1.5)
    ax2.plot(epochs, val_f1, "r-", label="Val F1", linewidth=1.5)
    ax2.set_xlabel("Epoch"); ax2.set_ylabel("F1"); ax2.set_title("F1 Score")
    ax2.legend(); ax2.grid(alpha=0.3)
    ax2.set_ylim(0, 1)

    plt.tight_layout()
    path = os.path.join(FIGS_DIR, "training_curves.png")
    plt.savefig(path, dpi=100, bbox_inches="tight")
    plt.close()
    print(f"[Eval] Training curves saved: {path}")


def generate_error_analysis(all_probs, all_labels, all_preds, split, threshold, n_examples=4):
    """Generate error analysis figures: TP, FP, FN, uncertain examples."""
    fig, axes = plt.subplots(4, n_examples, figsize=(4*n_examples, 16))
    fig.suptitle(f"Error Analysis ({split} set, threshold={threshold:.2f})", fontsize=12)

    categories = {
        "True Positive (Correct Change)": lambda p, l: (p == 1) & (l == 1),
        "False Positive (Wrong Change)": lambda p, l: (p == 1) & (l == 0),
        "False Negative (Missed Change)": lambda p, l: (p == 0) & (l == 1),
        "True Negative (Correct No-Change)": lambda p, l: (p == 0) & (l == 0),
    }

    for row_idx, (cat_name, cat_fn) in enumerate(categories.items()):
        count = 0
        for i in range(len(all_probs)):
            prob = all_probs[i]
            pred = all_preds[i]
            lbl = all_labels[i]
            mask = cat_fn(pred, lbl)
            if mask.sum() < 100:
                continue
            if count >= n_examples:
                break

            ax = axes[row_idx, count]
            im = ax.imshow(prob, cmap="RdYlGn_r", vmin=0, vmax=1)
            ax.contour(lbl, levels=[0.5], colors="blue", linewidths=1, alpha=0.7)
            ax.contour(pred.astype(float), levels=[0.5], colors="red", linewidths=1, alpha=0.7)
            if count == 0:
                ax.set_ylabel(cat_name, fontsize=8)
            ax.set_title(f"Sample {i}", fontsize=8)
            ax.axis("off")
            count += 1

        # Fill empty cells
        for j in range(count, n_examples):
            axes[row_idx, j].axis("off")
            if count == 0:
                axes[row_idx, j].set_ylabel(cat_name, fontsize=8)

    plt.tight_layout()
    path = os.path.join(ERROR_DIR, f"error_analysis_{split}.png")
    plt.savefig(path, dpi=80, bbox_inches="tight")
    plt.close()
    print(f"[Eval] Error analysis saved: {path}")


def generate_uncertainty_distribution(unc_values, split):
    """Plot uncertainty distribution histogram."""
    fig, ax = plt.subplots(figsize=(8, 4))
    ax.hist(unc_values.ravel(), bins=50, color="#3498db", edgecolor="black", alpha=0.7)
    ax.set_xlabel("Model Uncertainty (Std)")
    ax.set_ylabel("Pixel Count")
    ax.set_title(f"Uncertainty Distribution ({split} set)\nModel uncertainty from MC Dropout")
    ax.grid(alpha=0.3)
    plt.tight_layout()
    path = os.path.join(FIGS_DIR, "uncertainty_distribution.png")
    plt.savefig(path, dpi=100, bbox_inches="tight")
    plt.close()
    print(f"[Eval] Uncertainty distribution saved: {path}")


def main():
    parser = argparse.ArgumentParser(description="EcoTwin-XAI Evaluation")
    parser.add_argument("--split", default="test", choices=["test", "val"])
    parser.add_argument("--run-calibration", action="store_true", default=True)
    parser.add_argument("--run-uncertainty", action="store_true", default=True)
    args = parser.parse_args()

    print("=" * 60)
    print(f"ECOTWIN-XAI — FINAL EVALUATION on {args.split.upper()} SET")
    print("=" * 60)
    print("NOTE: Test set used for final evaluation only. Threshold frozen from validation.")

    config = load_config()
    threshold = load_threshold()
    bands = config.get("bands", ["B02", "B03", "B04", "B08"])
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # Load normalization and split info
    norm_stats = load_normalization_stats(RESULTS_DIR)
    train_indices, val_indices = load_split_indices(RESULTS_DIR)

    # Build and load model
    model = build_model(
        model_type=config.get("model_type", "siamese"),
        in_channels=len(bands),
        base_ch=config.get("base_ch", 32),
        dropout_rate=config.get("dropout_rate", 0.3),
    ).to(device)

    ckpt_path = os.path.join(CKPT_DIR, "best_model.pth")
    if not os.path.exists(ckpt_path):
        print(f"ERROR: Checkpoint not found: {ckpt_path}")
        sys.exit(1)

    ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()
    print(f"[Eval] Loaded checkpoint from epoch {ckpt.get('epoch', '?')}")

    # Dataset
    indices = None if args.split == "test" else val_indices
    ds = OSCDDataset(DATA_ROOT, args.split, bands=bands, augment=False,
                     norm_stats=norm_stats, indices=indices)
    loader = DataLoader(ds, batch_size=1, shuffle=False, num_workers=0)
    print(f"[Eval] Evaluating on {len(ds)} {args.split} samples...")

    # Collect predictions
    all_probs, all_labels, all_preds = [], [], []
    with torch.no_grad():
        for batch in loader:
            pre = batch["pre"].to(device)
            post = batch["post"].to(device)
            lbl = batch["label"]

            logits = model(pre, post)
            probs = torch.sigmoid(logits)[0, 0].cpu().numpy()
            lbl_np = lbl[0, 0].numpy()
            preds = (probs >= threshold).astype(np.uint8)

            all_probs.append(probs)
            all_labels.append(lbl_np)
            all_preds.append(preds)

    probs_all = np.stack(all_probs)
    labels_all = np.stack(all_labels)
    preds_all = np.stack(all_preds)

    # Final metrics
    metrics = compute_metrics(probs_all, labels_all, threshold=threshold)
    print(f"\n[Eval] FINAL METRICS ({args.split} set)")
    print(f"  Threshold:  {threshold:.3f}")
    print(f"  Precision:  {metrics['precision']:.4f}")
    print(f"  Recall:     {metrics['recall']:.4f}")
    print(f"  F1:         {metrics['f1']:.4f}")
    print(f"  IoU:        {metrics['iou']:.4f}")
    print(f"  Dice:       {metrics['dice']:.4f}")
    print(f"  Accuracy:   {metrics['accuracy']:.4f}")

    # Save metrics
    final_metrics = {
        "split": args.split,
        "model": config.get("model_name", "SiameseUNet"),
        "bands": bands,
        "threshold": threshold,
        "timestamp": datetime.datetime.now().isoformat(),
        **{k: round(v, 4) for k, v in metrics.items() if isinstance(v, float)},
        "note": "Final evaluation on frozen configuration. Test set used ONLY here.",
    }
    out_path = os.path.join(RESULTS_DIR, "final_metrics.json")
    with open(out_path, "w") as f:
        json.dump(final_metrics, f, indent=2)
    print(f"\n[Eval] Saved metrics to {out_path}")

    # Training curves
    hist_path = os.path.join(RESULTS_DIR, "training_history.json")
    if os.path.exists(hist_path):
        with open(hist_path) as f:
            hist_data = json.load(f)
        generate_training_curves(hist_data.get("history", []))

    # Error analysis
    generate_error_analysis(all_probs, all_labels, all_preds, args.split, threshold)

    # Calibration (only if using val split — never use test labels for calibration)
    if args.run_calibration and args.split == "val":
        print("\n[Eval] Running calibration analysis on validation set...")
        run_calibration_analysis(probs_all, labels_all, RESULTS_DIR, FIGS_DIR, split="validation")
    elif args.run_calibration and args.split == "test":
        print("[Eval] Calibration skipped: must be computed on validation set only.")
        print("[Eval] Re-run with --split val for calibration analysis.")

    # Uncertainty distribution (from MC Dropout)
    if args.run_uncertainty:
        print("\n[Eval] Computing uncertainty distribution...")
        from ml.uncertainty.mc_dropout import MCDropoutInference
        mc = MCDropoutInference(model, n_passes=10, device=device)
        unc_all = []
        for i in range(min(5, len(ds))):
            sample = ds[i]
            pre_t = sample["pre"].unsqueeze(0)
            post_t = sample["post"].unsqueeze(0)
            res = mc.predict_with_uncertainty(pre_t, post_t)
            unc_all.append(res["std"])
        generate_uncertainty_distribution(np.stack(unc_all), args.split)

    print(f"\n{'='*60}")
    print(f"EVALUATION COMPLETE")
    print(f"F1={metrics['f1']:.4f} | IoU={metrics['iou']:.4f} | Accuracy={metrics['accuracy']:.4f}")
    print(f"{'='*60}\n")


if __name__ == "__main__":
    main()
