"""
smoke_test.py
Dataset and model smoke test. Must pass before training.

Checks:
  1. Dataset loading
  2. Sample shapes and band counts
  3. Label validity
  4. Model forward pass
  5. Loss calculation
  6. Backward pass / gradients
  7. Inference
  8. Grad-CAM
  9. MC Dropout
  10. Save a sample figure

Run: python backend/scripts/smoke_test.py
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
import numpy as np
import torch
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

RESULTS_DIR = os.path.join(PROJECT_ROOT, "experiments", "results")
FIGS_DIR = os.path.join(PROJECT_ROOT, "experiments", "figures")
CKPT_DIR = os.path.join(PROJECT_ROOT, "experiments", "checkpoints")
DATA_ROOT = os.path.join(PROJECT_ROOT, "data", "oscd100")
os.makedirs(FIGS_DIR, exist_ok=True)

BANDS = ["B02", "B03", "B04", "B08"]
TARGET_SIZE = (256, 256)

PASS = "[PASS]"
FAIL = "[FAIL]"


def section(title):
    print(f"\n{'-'*60}")
    print(f"  {title}")
    print(f"{'-'*60}")


def check(condition, message):
    status = PASS if condition else FAIL
    print(f"  {status}: {message}")
    return condition


def main():
    all_ok = True
    print("=" * 60)
    print("ECOTWIN-XAI -- SMOKE TEST")
    print("=" * 60)

    # ── 1. Dataset loading ──────────────────────────────────────────────────
    section("1. Dataset Loading")
    try:
        from ml.datasets.oscd_dataset import OSCDDataset, load_split_indices
        from ml.datasets.normalization import load_normalization_stats

        train_indices, val_indices = load_split_indices(RESULTS_DIR)
        ok = check(train_indices is not None, f"Split info found: train={len(train_indices) if train_indices else 0}, val={len(val_indices) if val_indices else 0}")
        all_ok = all_ok and ok

        norm_stats = load_normalization_stats(RESULTS_DIR)
        ok = check(norm_stats is not None, f"Normalization stats found: {norm_stats.get('bands') if norm_stats else None}")
        all_ok = all_ok and ok

        train_ds = OSCDDataset(DATA_ROOT, "train", bands=BANDS, augment=False,
                               norm_stats=norm_stats, indices=train_indices[:3], target_size=TARGET_SIZE)
        val_ds = OSCDDataset(DATA_ROOT, "val", bands=BANDS, augment=False,
                             norm_stats=norm_stats, indices=val_indices[:2], target_size=TARGET_SIZE)
        test_ds = OSCDDataset(DATA_ROOT, "test", bands=BANDS, augment=False,
                              norm_stats=norm_stats, indices=None, target_size=TARGET_SIZE)

        print(f"\n  OSCD100 DATASET CHECK")
        print(f"  ---------------------")
        print(f"  Train samples: {len(train_indices) if train_indices else 0}")
        print(f"  Validation samples: {len(val_indices) if val_indices else 0}")
        print(f"  Test samples: {len(test_ds)}")
        print(f"\n  Available bands: {['B01','B02','B03','B04','B05','B06','B07','B08','B8A','B09','B10','B11','B12']}")
        print(f"  Selected bands: {BANDS}")
    except Exception as e:
        print(f"  {FAIL}: Dataset load exception: {e}")
        import traceback; traceback.print_exc()
        all_ok = False
        sys.exit(1)

    # ── 2. Sample validation ────────────────────────────────────────────────
    section("2. Sample Validation")
    sample = train_ds[0]
    pre, post, label = sample["pre"], sample["post"], sample["label"]

    ok = check(pre.shape == (len(BANDS), *TARGET_SIZE), f"Pre shape: {pre.shape}")
    all_ok = all_ok and ok
    ok = check(post.shape == (len(BANDS), *TARGET_SIZE), f"Post shape: {post.shape}")
    all_ok = all_ok and ok
    ok = check(label.shape == (1, *TARGET_SIZE), f"Label shape: {label.shape}")
    all_ok = all_ok and ok
    ok = check(not torch.isnan(pre).any(), "Pre: no NaN values")
    all_ok = all_ok and ok
    ok = check(not torch.isnan(post).any(), "Post: no NaN values")
    all_ok = all_ok and ok
    label_vals = torch.unique(label).tolist()
    ok = check(all(v in [0.0, 1.0] for v in label_vals), f"Label values valid: {label_vals}")
    all_ok = all_ok and ok

    print(f"\n  Image shape: {pre.shape}")
    print(f"  Label shape: {label.shape}")
    print(f"  Dataset status: {'VALID' if all_ok else 'INVALID'}")

    # ── 3. Model construction ───────────────────────────────────────────────
    section("3. Model Construction")
    device = torch.device("cpu")
    from ml.models.siamese_unet import SiameseUNet
    from ml.models.baseline import BaselineCNN

    siamese = SiameseUNet(in_channels=len(BANDS), base_ch=32, dropout_rate=0.3)
    baseline = BaselineCNN(in_channels=len(BANDS), base_channels=32)
    n_siamese = sum(p.numel() for p in siamese.parameters())
    n_baseline = sum(p.numel() for p in baseline.parameters())

    ok = check(n_siamese > 0, f"SiameseUNet parameters: {n_siamese:,}")
    all_ok = all_ok and ok
    ok = check(n_baseline > 0, f"BaselineCNN parameters: {n_baseline:,}")
    all_ok = all_ok and ok

    # ── 4. Forward pass ─────────────────────────────────────────────────────
    section("4. Forward Pass")
    pre_b = pre.unsqueeze(0)   # [1, C, H, W]
    post_b = post.unsqueeze(0)
    lbl_b = label.unsqueeze(0)  # [1, 1, H, W]

    try:
        logits_s = siamese(pre_b, post_b)
        ok = check(logits_s.shape == (1, 1, *TARGET_SIZE), f"Siamese output shape: {logits_s.shape}")
        all_ok = all_ok and ok

        logits_b = baseline(pre_b, post_b)
        ok = check(logits_b.shape == (1, 1, *TARGET_SIZE), f"Baseline output shape: {logits_b.shape}")
        all_ok = all_ok and ok
    except Exception as e:
        print(f"  {FAIL}: Forward pass exception: {e}")
        import traceback; traceback.print_exc()
        all_ok = False

    # ── 5. Loss calculation ─────────────────────────────────────────────────
    section("5. Loss Calculation")
    from ml.training.losses import CombinedLoss
    loss_fn = CombinedLoss(bce_weight=0.5, dice_weight=0.5)

    try:
        loss = loss_fn(logits_s, lbl_b)
        ok = check(torch.isfinite(loss), f"Loss value: {loss.item():.4f}")
        all_ok = all_ok and ok
    except Exception as e:
        print(f"  {FAIL}: Loss exception: {e}")
        all_ok = False

    # ── 6. Backward pass ────────────────────────────────────────────────────
    section("6. Backward Pass")
    try:
        siamese.zero_grad()
        loss.backward()
        has_grad = any(p.grad is not None and p.grad.abs().sum() > 0
                       for p in siamese.parameters() if p.requires_grad)
        ok = check(has_grad, "Gradients are non-zero")
        all_ok = all_ok and ok
    except Exception as e:
        print(f"  {FAIL}: Backward pass exception: {e}")
        all_ok = False

    # ── 7. Inference ────────────────────────────────────────────────────────
    section("7. Inference (eval mode)")
    siamese.eval()
    with torch.no_grad():
        probs = torch.sigmoid(siamese(pre_b, post_b))
    ok = check(probs.min() >= 0 and probs.max() <= 1, f"Probabilities in [0,1]: min={probs.min():.4f}, max={probs.max():.4f}")
    all_ok = all_ok and ok

    # ── 8. Grad-CAM ─────────────────────────────────────────────────────────
    section("8. Grad-CAM")
    try:
        from ml.explainability.gradcam import GradCAM
        gc = GradCAM(siamese)
        cam = gc.compute(pre_b, post_b)
        ok = check(cam.shape == TARGET_SIZE, f"CAM shape: {cam.shape}")
        all_ok = all_ok and ok
        ok = check(cam.min() >= 0 and cam.max() <= 1, f"CAM values in [0,1]: {cam.min():.3f}-{cam.max():.3f}")
        all_ok = all_ok and ok
    except Exception as e:
        print(f"  {FAIL}: Grad-CAM exception: {e}")
        import traceback; traceback.print_exc()
        all_ok = False

    # ── 9. MC Dropout ───────────────────────────────────────────────────────
    section("9. MC Dropout Uncertainty")
    try:
        from ml.uncertainty.mc_dropout import MCDropoutInference
        mc = MCDropoutInference(siamese, n_passes=5, device=device)
        unc_result = mc.predict_with_uncertainty(pre_b, post_b)
        ok = check("mean_prob" in unc_result and "std" in unc_result, "Uncertainty result has mean_prob and std")
        all_ok = all_ok and ok
        ok = check(unc_result["std"].min() >= 0, f"Std >= 0: {unc_result['std'].min():.4f}")
        all_ok = all_ok and ok
    except Exception as e:
        print(f"  {FAIL}: MC Dropout exception: {e}")
        all_ok = False

    # ── 10. Save sample figure ──────────────────────────────────────────────
    section("10. Sample Visualization")
    try:
        pre_np = pre[:3].numpy().transpose(1, 2, 0)  # RGB
        pre_np = (pre_np - pre_np.min()) / (pre_np.max() - pre_np.min() + 1e-8)
        post_np = post[:3].numpy().transpose(1, 2, 0)
        post_np = (post_np - post_np.min()) / (post_np.max() - post_np.min() + 1e-8)
        lbl_np = label[0].numpy()
        prob_np = probs[0, 0].numpy()

        fig, axes = plt.subplots(1, 4, figsize=(16, 4))
        fig.suptitle("EcoTwin-XAI — Smoke Test Sample", fontsize=12)
        axes[0].imshow(pre_np); axes[0].set_title("Pre (RGB)"); axes[0].axis("off")
        axes[1].imshow(post_np); axes[1].set_title("Post (RGB)"); axes[1].axis("off")
        axes[2].imshow(lbl_np, cmap="RdYlGn_r"); axes[2].set_title("Label"); axes[2].axis("off")
        axes[3].imshow(prob_np, cmap="RdYlGn_r", vmin=0, vmax=1); axes[3].set_title("Prediction"); axes[3].axis("off")
        plt.tight_layout()
        fig_path = os.path.join(FIGS_DIR, "smoke_test_sample.png")
        plt.savefig(fig_path, dpi=80); plt.close()
        ok = check(os.path.exists(fig_path), f"Figure saved: {fig_path}")
        all_ok = all_ok and ok
    except Exception as e:
        print(f"  {FAIL}: Visualization exception: {e}")
        all_ok = False

    # ── Final result ────────────────────────────────────────────────────────
    print("\n" + "=" * 60)
    if all_ok:
        print("SMOKE TEST RESULT: ALL CHECKS PASSED ✓")
        print("Safe to proceed with training.")
    else:
        print("SMOKE TEST RESULT: SOME CHECKS FAILED ✗")
        print("Fix issues before training.")
    print("=" * 60)

    return 0 if all_ok else 1


if __name__ == "__main__":
    sys.exit(main())
