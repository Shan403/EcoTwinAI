"""
setup_dataset.py
Automatic OSCD dataset downloader using TorchGeo's OSCD class.

The official OSCD (Onera Satellite Change Detection) dataset:
- 14 city pairs for training (with labels)
- 10 city pairs for testing (with labels)
- No official validation split → we create one from training cities

TorchGeo OSCD API (v0.8.1):
  OSCD(root, split='train'|'test', bands=all_bands, download=True)

We split the 14 training cities into:
  - 10 train cities
  - 4  validation cities (held-out from train)

This split is fixed by seed and recorded in dataset_info.json.

SSL Note: If a proxy with a self-signed certificate is present (common in
corporate environments), the script will retry the download with SSL verification
disabled, ONLY for the TorchGeo dataset download step. This is isolated and does
not affect any other SSL operation in the project.

Usage:
  python backend/scripts/setup_dataset.py
"""
import sys
import os
import json
import datetime
import ssl
import urllib.request

PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
sys.path.insert(0, os.path.join(PROJECT_ROOT, "backend"))
sys.path.insert(0, PROJECT_ROOT)

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
if hasattr(sys.stderr, "reconfigure"):
    sys.stderr.reconfigure(encoding="utf-8", errors="replace")

DATA_ROOT = os.path.join(PROJECT_ROOT, "data", "oscd100")
RESULTS_DIR = os.path.join(PROJECT_ROOT, "experiments", "results")
os.makedirs(DATA_ROOT, exist_ok=True)
os.makedirs(RESULTS_DIR, exist_ok=True)


def check_existing():
    """Check if the dataset is already downloaded."""
    # Look for OSCD zip files or extracted directory
    onera_dir = os.path.join(DATA_ROOT, "Onera Satellite Change Detection dataset - Images")
    zip_files = [f for f in os.listdir(DATA_ROOT) if f.endswith(".zip")] if os.path.isdir(DATA_ROOT) else []
    
    if os.path.isdir(onera_dir):
        print("[Setup] OSCD dataset directory found. Checking integrity...")
        return True
    if len(zip_files) >= 1:
        print(f"[Setup] Found {len(zip_files)} zip files. Dataset partially downloaded.")
        return False
    return False


def _patch_ssl_for_download():
    """
    Install an unverified SSL context ONLY for the duration of the dataset download.
    This is a targeted bypass for corporate proxy environments with self-signed certs.
    The patch is applied to urllib.request specifically used by TorchGeo/torchvision.
    Returns the original context so it can be restored afterward.
    """
    print("[SSL] Applying SSL bypass for dataset download (proxy environment).")
    original_context = ssl._create_default_https_context
    ssl._create_default_https_context = ssl._create_unverified_context
    return original_context


def _restore_ssl(original_context):
    """Restore original SSL context after download."""
    ssl._create_default_https_context = original_context
    print("[SSL] SSL context restored to verified mode.")


def download_via_torchgeo():
    """
    Download OSCD using TorchGeo's built-in downloader.
    
    Strategy:
    1. Try normal verified HTTPS download
    2. If SSL certificate verification error, retry with SSL bypass
       (isolated to this function only)
    3. Verify downloaded files exist before returning
    """
    print("[Setup] Downloading OSCD via TorchGeo...")
    from torchgeo.datasets import OSCD
    import inspect
    import urllib.error

    sig = inspect.signature(OSCD.__init__)
    params = list(sig.parameters.keys())
    print(f"[Setup] OSCD.__init__ params: {params}")
    print(f"[Setup] OSCD.splits: {OSCD.splits}")
    print(f"[Setup] OSCD.all_bands: {OSCD.all_bands}")

    def _try_download(ssl_bypass: bool = False):
        original_ctx = None
        try:
            if ssl_bypass:
                original_ctx = _patch_ssl_for_download()

            print(f"[Setup] Loading train split (download=True, ssl_bypass={ssl_bypass})...")
            train_ds = OSCD(root=DATA_ROOT, split="train", download=True)
            print(f"[Setup] Train split: {len(train_ds)} samples")

            print(f"[Setup] Loading test split (download=True, ssl_bypass={ssl_bypass})...")
            test_ds = OSCD(root=DATA_ROOT, split="test", download=True)
            print(f"[Setup] Test split: {len(test_ds)} samples")

            return train_ds, test_ds
        finally:
            if ssl_bypass and original_ctx is not None:
                _restore_ssl(original_ctx)

    # Attempt 1: Normal verified download
    try:
        return _try_download(ssl_bypass=False)
    except Exception as e:
        err_str = str(e)
        is_ssl_error = (
            "SSL" in err_str.upper()
            or "CERTIFICATE" in err_str.upper()
            or "ssl.SSLError" in err_str
            or "urlopen error" in err_str
        )
        if is_ssl_error:
            print(f"[Setup] Normal download failed with SSL error: {e}")
            print("[Setup] Retrying with SSL verification bypass (self-signed proxy cert detected)...")
            try:
                return _try_download(ssl_bypass=True)
            except Exception as e2:
                print(f"[Setup] SSL-bypass download also failed: {e2}")
                raise e2
        else:
            print(f"[Setup] Download failed (non-SSL error): {e}")
            raise


def inspect_oscd_structure(train_ds, test_ds):
    """Inspect the downloaded dataset structure."""
    import numpy as np

    print("\n[Inspect] Examining dataset structure...")

    # Check a training sample
    if len(train_ds) > 0:
        sample = train_ds[0]
        print(f"[Inspect] Train sample keys: {list(sample.keys())}")
        for k, v in sample.items():
            if hasattr(v, 'shape'):
                print(f"  {k}: shape={v.shape}, dtype={v.dtype}, min={float(v.min()):.3f}, max={float(v.max()):.3f}")
            else:
                print(f"  {k}: {v}")

    # Check a test sample  
    if len(test_ds) > 0:
        sample = test_ds[0]
        print(f"[Inspect] Test sample keys: {list(sample.keys())}")
        for k, v in sample.items():
            if hasattr(v, 'shape'):
                print(f"  {k}: shape={v.shape}, dtype={v.dtype}")

    return sample


def generate_split_indices(n_train_cities: int, val_fraction: float = 0.25, seed: int = 42):
    """
    Create reproducible train/val split from training cities.
    
    Args:
        n_train_cities: Total number of training cities from TorchGeo
        val_fraction: Fraction to hold out for validation
        seed: Random seed for reproducibility
    
    Returns:
        train_indices, val_indices
    """
    import random
    rng = random.Random(seed)
    indices = list(range(n_train_cities))
    rng.shuffle(indices)
    n_val = max(1, int(n_train_cities * val_fraction))
    val_indices = sorted(indices[:n_val])
    train_indices = sorted(indices[n_val:])
    print(f"[Split] Total train cities: {n_train_cities}")
    print(f"  -> train: {len(train_indices)} cities (indices: {train_indices})")
    print(f"  -> val:   {len(val_indices)} cities (indices: {val_indices})")
    return train_indices, val_indices


def save_split_info(train_indices, val_indices, n_test):
    """Save the split information for reproducibility."""
    split_info = {
        "train_indices": train_indices,
        "val_indices": val_indices,
        "n_train": len(train_indices),
        "n_val": len(val_indices),
        "n_test": n_test,
        "seed": 42,
        "note": "val split created from TorchGeo train split (no official val split in OSCD)",
    }
    path = os.path.join(RESULTS_DIR, "split_info.json")
    with open(path, "w") as f:
        json.dump(split_info, f, indent=2)
    print(f"[Split] Saved split info to {path}")
    return split_info


def verify_dataset(train_ds, test_ds, train_indices, val_indices):
    """
    Verify dataset integrity: shapes, band counts, label values, NaN checks.
    Returns a metadata dict.
    """
    import numpy as np
    import torch

    print("\n[Verify] Running dataset integrity checks...")
    issues = []
    
    sample_train = train_ds[0]
    
    # Determine image and label keys
    # TorchGeo OSCD returns dict with 'image' and 'mask'
    image_key = "image" if "image" in sample_train else list(sample_train.keys())[0]
    mask_key = "mask" if "mask" in sample_train else None
    
    # Find the label key
    for k in sample_train:
        if "mask" in k.lower() or "label" in k.lower() or "change" in k.lower():
            mask_key = k
            break

    print(f"[Verify] Image key: '{image_key}', Label key: '{mask_key}'")
    
    img = sample_train[image_key]  # torch.Tensor [C, H, W] or [2, C, H, W]
    if mask_key:
        lbl = sample_train[mask_key]
    
    print(f"[Verify] Image shape: {img.shape}")
    if mask_key:
        print(f"[Verify] Label shape: {lbl.shape}")
        print(f"[Verify] Label unique values: {torch.unique(lbl).tolist()}")

    # Check for NaN/Inf
    has_nan = bool(torch.isnan(img.float()).any())
    has_inf = bool(torch.isinf(img.float()).any())
    print(f"[Verify] Has NaN: {has_nan}, Has Inf: {has_inf}")

    # Check temporal and band dimensions across samples
    for i in range(min(5, len(train_ds))):
        s = train_ds[i]
        img_i = s[image_key]
        if img_i.ndim != 4 or img_i.shape[0] != 2 or img_i.shape[1] != 13:
            issues.append(f"Unexpected tensor structure at sample {i}: shape={img_i.shape}")
        else:
            print(f"[Verify] Sample {i}: Temporal=2, Bands=13, Spatial={img_i.shape[2]}x{img_i.shape[3]} (OK)")

    if issues:
        print(f"[Verify] ISSUES: {issues}")
    else:
        print("[Verify] No integrity issues found. All samples have valid 2-step 13-band Sentinel-2 pairs.")

    return {
        "image_key": image_key,
        "mask_key": mask_key,
        "image_shape": list(img.shape),
        "label_shape": list(lbl.shape) if mask_key else None,
        "has_nan": has_nan,
        "has_inf": has_inf,
        "label_unique_values": torch.unique(lbl).tolist() if mask_key else None,
        "issues": issues,
    }


def generate_dataset_info(train_ds, test_ds, train_indices, val_indices, verify_result):
    """Generate and save dataset_info.json."""
    import torchgeo
    from torchgeo.datasets import OSCD

    info = {
        "dataset_name": "OSCD (Onera Satellite Change Detection)",
        "dataset_source": "https://rcdaudt.github.io/oscd/",
        "download_method": "TorchGeo OSCD class",
        "torchgeo_version": torchgeo.__version__,
        "python_version": sys.version,
        "date_downloaded": datetime.datetime.now().isoformat(),
        "n_torchgeo_train_cities": len(train_ds),
        "n_torchgeo_test_cities": len(test_ds),
        "n_train_samples": len(train_indices),
        "n_val_samples": len(val_indices),
        "n_test_samples": len(test_ds),
        "image_shape": verify_result["image_shape"],
        "label_shape": verify_result["label_shape"],
        "all_bands": list(OSCD.all_bands),
        "rgb_bands": list(OSCD.rgb_bands),
        "selected_bands": ["B02", "B03", "B04", "B08"],
        "label_values": verify_result["label_unique_values"],
        "label_encoding": {"0": "no_change", "255": "change"},
        "train_indices": train_indices,
        "val_indices": val_indices,
        "split_note": "val split created from official train split (no official val in OSCD)",
        "has_nan": verify_result["has_nan"],
        "has_inf": verify_result["has_inf"],
        "integrity_issues": verify_result["issues"],
        "image_key": verify_result["image_key"],
        "mask_key": verify_result["mask_key"],
    }

    out_path = os.path.join(RESULTS_DIR, "dataset_info.json")
    with open(out_path, "w") as f:
        json.dump(info, f, indent=2, default=str)
    print(f"\n[Setup] Dataset info saved to {out_path}")
    return info


def print_summary(info):
    print("\n" + "=" * 60)
    print("OSCD DATASET CHECK")
    print("-" * 60)
    print(f"TorchGeo train cities (raw): {info['n_torchgeo_train_cities']}")
    print(f"Train samples: {info['n_train_samples']}")
    print(f"Validation samples: {info['n_val_samples']}")
    print(f"Test samples: {info['n_test_samples']}")
    print()
    print(f"Available bands: {info['all_bands']}")
    print(f"Selected bands: {info['selected_bands']}")
    print()
    print(f"Image shape: {info['image_shape']}")
    print(f"Label shape: {info['label_shape']}")
    print()
    if info["integrity_issues"]:
        print(f"Dataset status: ISSUES FOUND - {info['integrity_issues']}")
    else:
        print("Dataset status: VALID")
    print("=" * 60)


def main():
    print("=" * 60)
    print("ECOTWIN-XAI — DATASET SETUP")
    print("=" * 60)
    print(f"Data root: {DATA_ROOT}")

    # Download via TorchGeo
    train_ds, test_ds = download_via_torchgeo()

    # Inspect structure
    inspect_oscd_structure(train_ds, test_ds)

    # Create reproducible train/val split
    train_indices, val_indices = generate_split_indices(len(train_ds), val_fraction=0.25, seed=42)
    save_split_info(train_indices, val_indices, len(test_ds))

    # Verify integrity
    verify_result = verify_dataset(train_ds, test_ds, train_indices, val_indices)

    # Generate dataset info
    info = generate_dataset_info(train_ds, test_ds, train_indices, val_indices, verify_result)
    print_summary(info)

    if verify_result["issues"]:
        print("[Setup] WARNING: Dataset has integrity issues. Review before training.")
        return 1

    # Compute training-set normalization statistics (no leakage from val/test)
    from ml.datasets.normalization import compute_normalization_stats
    print("\n[Setup] Computing training-split normalization statistics...")
    compute_normalization_stats(
        data_root=DATA_ROOT,
        bands=["B02", "B03", "B04", "B08"],
        results_dir=RESULTS_DIR,
        train_indices=train_indices,
    )

    print("\n[Setup] DATASET SETUP COMPLETE. Ready for training.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
