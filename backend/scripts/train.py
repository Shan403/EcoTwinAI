"""
train.py
Full training pipeline for EcoTwin-XAI change detection models.

Usage:
  python backend/scripts/train.py [--model siamese|baseline] [--bands B02 B03 B04 B08]
                                  [--epochs 50] [--batch-size 4] [--lr 1e-3]
                                  [--base-ch 32] [--no-augment] [--seed 42]
                                  [--exp-name my_experiment]

Phases:
  1. Load dataset (TorchGeo OSCD + train/val split indices)
  2. Compute/load normalization stats (train-only)
  3. Build model + loss + optimizer + scheduler
  4. Training loop with validation per epoch
  5. Early stopping on val F1
  6. Reload best checkpoint
  7. Threshold optimization on validation set
  8. Save training history + model config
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

import argparse
import json
import time
import random
import datetime
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
import shutil

from ml.datasets.oscd_dataset import OSCDDataset, load_split_indices
from ml.datasets.normalization import compute_normalization_stats, load_normalization_stats
from ml.models.siamese_unet import build_model
from ml.training.losses import CombinedLoss, estimate_pos_weight
from ml.evaluation.metrics import compute_batch_metrics, optimize_threshold


def set_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def parse_args():
    p = argparse.ArgumentParser(description="EcoTwin-XAI Training")
    p.add_argument("--model", type=str, default="siamese", choices=["siamese", "baseline"])
    p.add_argument("--bands", nargs="+", default=["B02", "B03", "B04", "B08"])
    p.add_argument("--base-ch", type=int, default=32)
    p.add_argument("--dropout", type=float, default=0.25)
    p.add_argument("--epochs", type=int, default=50)
    p.add_argument("--batch-size", type=int, default=4)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--bce-weight", type=float, default=0.35)
    p.add_argument("--dice-weight", type=float, default=0.65)
    p.add_argument("--use-focal", action="store_true", default=False)
    p.add_argument("--focal-alpha", type=float, default=0.6)
    p.add_argument("--focal-gamma", type=float, default=2.0)
    p.add_argument("--use-pos-weight", action="store_true", default=True)
    p.add_argument("--pos-weight", type=float, default=None)
    p.add_argument("--max-pos-weight", type=float, default=4.0)
    p.add_argument("--no-augment", action="store_true")
    p.add_argument("--early-stop", type=int, default=15)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--target-size", type=int, nargs=2, default=[256, 256])
    p.add_argument("--exp-name", type=str, default=None)
    return p.parse_args()


def estimate_pos_weight_torchgeo(data_root, train_indices, max_weight=4.0):
    """Estimate positive class weight from training labels via TorchGeo."""
    from torchgeo.datasets import OSCD
    import torch
    tg_ds = OSCD(root=data_root, split="train", download=False)
    n_pos, n_neg = 0, 0
    for idx in train_indices[:20]:  # Sample first 20 for speed
        sample = tg_ds[idx]
        mask = sample.get("mask", sample.get("label")).float()
        # Normalize mask: if max > 1, scale by 255, else keep binary 0/1
        if mask.max() > 1.0:
            mask = (mask / 255.0).clamp(0, 1)
        else:
            mask = (mask > 0.5).float()
        n_pos += int((mask > 0.5).sum())
        n_neg += int((mask <= 0.5).sum())
    if n_pos == 0:
        return 1.0
    pw = n_neg / n_pos
    clamped_pw = min(float(pw), max_weight)
    print(f"[Loss] raw pos_weight={pw:.2f}, clamped pos_weight={clamped_pw:.2f} (pos={n_pos}, neg={n_neg})")
    return clamped_pw


def run_epoch(model, loader, loss_fn, optimizer, device, scaler, is_train, threshold=0.5):
    """Run one training or validation epoch. Returns avg loss, metrics, probs, labels."""
    model.train() if is_train else model.eval()
    total_loss = 0.0
    all_probs, all_labels = [], []

    ctx = torch.enable_grad() if is_train else torch.no_grad()
    with ctx:
        for batch in loader:
            pre = batch["pre"].to(device)
            post = batch["post"].to(device)
            label = batch["label"].to(device)

            use_amp = (scaler is not None)
            with torch.cuda.amp.autocast(enabled=use_amp):
                logits = model(pre, post)
                loss = loss_fn(logits, label)

            if is_train:
                optimizer.zero_grad()
                if scaler is not None:
                    scaler.scale(loss).backward()
                    scaler.step(optimizer)
                    scaler.update()
                else:
                    loss.backward()
                    optimizer.step()

            total_loss += loss.item() * pre.shape[0]
            probs = torch.sigmoid(logits).detach().cpu().numpy()  # [B, 1, H, W]
            lbl = label.cpu().numpy()                              # [B, 1, H, W]
            all_probs.append(probs)
            all_labels.append(lbl)

    avg_loss = total_loss / max(len(loader.dataset), 1)
    probs_np = np.concatenate(all_probs, axis=0)[:, 0, :, :]   # [N, H, W]
    labels_np = np.concatenate(all_labels, axis=0)[:, 0, :, :] # [N, H, W]
    metrics = compute_batch_metrics(probs_np, labels_np, threshold=threshold)
    return avg_loss, metrics, probs_np, labels_np


def main():
    args = parse_args()
    set_seed(args.seed)

    DATA_ROOT = os.path.join(PROJECT_ROOT, "data", "oscd100")
    RESULTS_DIR = os.path.join(PROJECT_ROOT, "experiments", "results")
    CKPT_DIR = os.path.join(PROJECT_ROOT, "experiments", "checkpoints")
    FIGS_DIR = os.path.join(PROJECT_ROOT, "experiments", "figures")
    os.makedirs(RESULTS_DIR, exist_ok=True)
    os.makedirs(CKPT_DIR, exist_ok=True)
    os.makedirs(FIGS_DIR, exist_ok=True)

    exp_name = args.exp_name or f"{args.model}_{'_'.join(args.bands)}_{datetime.datetime.now().strftime('%Y%m%d_%H%M%S')}"
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    print(f"\n{'='*60}")
    print(f"ECOTWIN-XAI TRAINING: {exp_name}")
    print(f"{'='*60}")
    print(f"Model={args.model} | Bands={args.bands} | Device={device}")
    print(f"Epochs={args.epochs} | LR={args.lr} | Batch={args.batch_size}")

    # Load split indices
    train_indices, val_indices = load_split_indices(RESULTS_DIR)
    if train_indices is None:
        raise RuntimeError("Run setup_dataset.py first to create split_info.json")

    # Normalization
    norm_stats = load_normalization_stats(RESULTS_DIR)
    if norm_stats is None or norm_stats.get("bands") != args.bands:
        print("[Train] Computing normalization stats...")
        norm_stats = compute_normalization_stats(DATA_ROOT, args.bands, RESULTS_DIR, train_indices,
                                                  target_size=tuple(args.target_size))
    else:
        print("[Train] Loaded existing normalization stats.")

    # Datasets
    target_size = tuple(args.target_size)
    augment = not args.no_augment
    train_ds = OSCDDataset(DATA_ROOT, "train", bands=args.bands, augment=augment,
                           norm_stats=norm_stats, indices=train_indices, target_size=target_size)
    val_ds = OSCDDataset(DATA_ROOT, "val", bands=args.bands, augment=False,
                         norm_stats=norm_stats, indices=val_indices, target_size=target_size)

    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True, num_workers=0)
    val_loader = DataLoader(val_ds, batch_size=args.batch_size, shuffle=False, num_workers=0)
    print(f"[Train] Train: {len(train_ds)} | Val: {len(val_ds)}")

    # Model
    model = build_model(
        model_type=args.model,
        in_channels=len(args.bands),
        base_ch=args.base_ch,
        dropout_rate=args.dropout if args.model == "siamese" else 0.0,
    ).to(device)
    n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"[Train] {model.model_name}: {n_params:,} parameters")

    # Loss
    if args.pos_weight is not None:
        pos_weight = args.pos_weight
    elif args.use_pos_weight:
        pos_weight = estimate_pos_weight_torchgeo(DATA_ROOT, train_indices, max_weight=args.max_pos_weight)
    else:
        pos_weight = None

    loss_fn = CombinedLoss(
        bce_weight=args.bce_weight,
        dice_weight=args.dice_weight,
        pos_weight=pos_weight,
        use_focal=args.use_focal,
        focal_alpha=args.focal_alpha,
        focal_gamma=args.focal_gamma,
    )

    # Optimizer + Scheduler
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs, eta_min=1e-6)
    scaler = torch.cuda.amp.GradScaler() if device.type == "cuda" else None

    # Training loop
    history = []
    best_val_f1 = -1.0
    best_val_metrics = {}
    best_epoch = 0
    patience_counter = 0
    CKPT_PATH = os.path.join(CKPT_DIR, f"best_{exp_name}.pth")

    for epoch in range(1, args.epochs + 1):
        t0 = time.time()
        train_loss, train_m, _, _ = run_epoch(model, train_loader, loss_fn, optimizer, device, scaler, True)
        val_loss, val_m, _, _ = run_epoch(model, val_loader, loss_fn, None, device, None, False)
        scheduler.step()
        elapsed = time.time() - t0
        lr = scheduler.get_last_lr()[0]

        record = {
            "epoch": epoch,
            "train_loss": round(train_loss, 5),
            "val_loss": round(val_loss, 5),
            "train_f1": round(train_m["f1"], 4),
            "val_f1": round(val_m["f1"], 4),
            "train_iou": round(train_m["iou"], 4),
            "val_iou": round(val_m["iou"], 4),
            "lr": lr,
            "elapsed_s": round(elapsed, 1),
        }
        history.append(record)
        print(f"Ep {epoch:3d}/{args.epochs} | TrLoss={train_loss:.4f} TrF1={train_m['f1']:.4f} | "
              f"ValLoss={val_loss:.4f} ValF1={val_m['f1']:.4f} ValIoU={val_m['iou']:.4f} | {elapsed:.1f}s")

        if val_m["f1"] > best_val_f1:
            best_val_f1 = val_m["f1"]
            best_val_metrics = val_m
            best_epoch = epoch
            patience_counter = 0
            torch.save({
                "model_state_dict": model.state_dict(),
                "epoch": epoch,
                "val_f1": val_m["f1"],
                "val_iou": val_m["iou"],
                "config": model.get_config() if hasattr(model, "get_config") else {},
                "bands": args.bands,
                "norm_stats": norm_stats,
            }, CKPT_PATH)
            print(f"  ✓ Checkpoint saved (val_f1={best_val_f1:.4f})")
        else:
            patience_counter += 1
            if patience_counter >= args.early_stop:
                print(f"[Train] Early stopping at epoch {epoch}")
                break

    # Threshold optimization on validation (using best model)
    print("\n[Train] Threshold optimization on validation set...")
    ckpt = torch.load(CKPT_PATH, map_location=device, weights_only=False)
    model.load_state_dict(ckpt["model_state_dict"])
    _, _, val_probs, val_labels = run_epoch(model, val_loader, loss_fn, None, device, None, False)
    probs_list = [val_probs[i] for i in range(val_probs.shape[0])]
    labels_list = [val_labels[i] for i in range(val_labels.shape[0])]
    thresh_result = optimize_threshold(probs_list, labels_list)

    # Save threshold (frozen)
    with open(os.path.join(RESULTS_DIR, "threshold.json"), "w") as f:
        json.dump({**thresh_result, "exp_name": exp_name, "frozen": True,
                   "timestamp": datetime.datetime.now().isoformat()}, f, indent=2)

    # Save training history
    with open(os.path.join(RESULTS_DIR, "training_history.json"), "w") as f:
        json.dump({
            "exp_name": exp_name, "model": args.model, "bands": args.bands,
            "epochs_trained": len(history), "best_epoch": best_epoch,
            "best_val_f1": best_val_f1, "best_val_metrics": best_val_metrics,
            "threshold": thresh_result["best_threshold"], "history": history,
        }, f, indent=2)

    # Save model config
    with open(os.path.join(CKPT_DIR, "model_config.json"), "w") as f:
        json.dump({
            "exp_name": exp_name, "model_type": args.model,
            "model_name": getattr(model, "model_name", args.model),
            "in_channels": len(args.bands), "bands": args.bands,
            "base_ch": args.base_ch, "dropout_rate": args.dropout,
            "best_checkpoint": CKPT_PATH,
            "best_val_f1": best_val_f1, "best_val_iou": best_val_metrics.get("iou", 0.0),
            "threshold": thresh_result["best_threshold"],
            "seed": args.seed, "timestamp": datetime.datetime.now().isoformat(),
            "n_params": n_params, "target_size": args.target_size,
        }, f, indent=2)

    # Copy as best_model.pth
    shutil.copy(CKPT_PATH, os.path.join(CKPT_DIR, "best_model.pth"))

    print(f"\n{'='*60}")
    print(f"TRAINING COMPLETE: {exp_name}")
    print(f"Best epoch: {best_epoch} | Val F1: {best_val_f1:.4f} | Val IoU: {best_val_metrics.get('iou',0):.4f}")
    print(f"Threshold: {thresh_result['best_threshold']:.2f}")
    print(f"Checkpoint: {os.path.join(CKPT_DIR, 'best_model.pth')}")
    print(f"{'='*60}\n")


if __name__ == "__main__":
    main()
