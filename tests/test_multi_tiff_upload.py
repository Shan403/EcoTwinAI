"""
test_multi_tiff_upload.py
Comprehensive test suite for the Multi-TIFF upload, Sentinel-2 band detection,
preview generation, spatial metadata preservation, and inference pipeline.
"""
import os
import sys
import glob
import tempfile
import numpy as np
import pytest

PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
BACKEND_DIR = os.path.join(PROJECT_ROOT, "backend")
sys.path.insert(0, BACKEND_DIR)
sys.path.insert(0, PROJECT_ROOT)

from fastapi.testclient import TestClient
from app.main import app
from app.services.multiband_stacking import (
    detect_band_from_filename,
    stack_bands_from_files,
    validate_multiband_compat,
    make_true_color_preview,
    make_false_color_preview,
    REQUIRED_BANDS,
)


@pytest.fixture(scope="module")
def client():
    with TestClient(app) as c:
        yield c


def test_band_detection_patterns():
    """Verify band detection works for various Sentinel-2 naming conventions."""
    assert detect_band_from_filename("B02.tif") == "B02"
    assert detect_band_from_filename("b03.tiff") == "B03"
    assert detect_band_from_filename("ROI_0001_B04_10m.tif") == "B04"
    assert detect_band_from_filename("S2A_OPER_MSI_L1C_TL_EPA__20161227T091305_A001222_T22LHH_B08.tif") == "B08"
    assert detect_band_from_filename("T22LHH_20171015T133221_B02.tif") == "B02"
    assert detect_band_from_filename("B8A.tif") == "B8A"
    assert detect_band_from_filename("random_photo.tif") is None


def test_preview_generation():
    """Verify True Color and False Color previews generate valid [H, W, 3] arrays."""
    # Synthetic 4-band array [4, 64, 64] with realistic Sentinel-2 DN values (400-3000)
    arr = np.random.uniform(400, 3000, (4, 64, 64)).astype(np.float32)
    tc = make_true_color_preview(arr, max_dim=64)
    fc = make_false_color_preview(arr, max_dim=64)

    assert len(tc) == 64
    assert len(tc[0]) == 64
    assert len(tc[0][0]) == 3
    # Check values in [0, 255]
    assert 0 <= tc[32][32][0] <= 255

    assert len(fc) == 64
    assert len(fc[0]) == 64
    assert len(fc[0][0]) == 3


def test_multi_tiff_validation_and_inference_real_oscd(client):
    """Test full multi-TIFF upload and inference with real OSCD100 files."""
    b_files = sorted(glob.glob("data/oscd100/**/aguasclaras/imgs_1/*B0[2348]*.tif", recursive=True))
    a_files = sorted(glob.glob("data/oscd100/**/aguasclaras/imgs_2/*B0[2348]*.tif", recursive=True))

    if len(b_files) < 4 or len(a_files) < 4:
        pytest.skip("OSCD100 aguasclaras files not available")

    # 1. Test /upload/validate with individual band files
    files = [("before_images", (os.path.basename(f), open(f, "rb"), "image/tiff")) for f in b_files] + \
            [("after_images", (os.path.basename(f), open(f, "rb"), "image/tiff")) for f in a_files]

    val_res = client.post("/upload/validate", files=files)
    assert val_res.status_code == 200
    val_data = val_res.json()
    assert val_data["valid"] is True
    assert val_data["overall_status"] in ("good", "warning")
    assert "before_rgb" in val_data
    assert "before_nir" in val_data
    assert "leaflet_bounds" in val_data
    assert val_data["leaflet_bounds"] is not None

    # 2. Test /upload/predict with individual band files
    files_predict = [("before_images", (os.path.basename(f), open(f, "rb"), "image/tiff")) for f in b_files] + \
                    [("after_images", (os.path.basename(f), open(f, "rb"), "image/tiff")) for f in a_files]

    pred_res = client.post(
        "/upload/predict",
        files=files_predict,
        data={"n_mc_passes": 5, "uncertainty_threshold": 0.1, "tile_overlap": 32},
    )
    assert pred_res.status_code == 200
    pred_data = pred_res.json()
    assert pred_data["success"] is True
    assert "session_id" in pred_data
    assert "probability_map" in pred_data
    assert "change_map" in pred_data
    assert "uncertainty_std" in pred_data
    assert "cam_map" in pred_data
    assert len(pred_data["hotspots"]) > 0
    assert pred_data["leaflet_bounds"] is not None

    session_id = pred_data["session_id"]

    # 3. Test GeoTIFF export
    gt_res = client.get(f"/upload/export_geotiff/{session_id}/change_map")
    assert gt_res.status_code == 200
    assert gt_res.headers["content-type"] == "image/tiff"
    assert len(gt_res.content) > 1000

    # 4. Test PNG export
    png_res = client.get(f"/upload/export/{session_id}/change_map")
    assert png_res.status_code == 200
    assert png_res.headers["content-type"] == "image/png"


def test_missing_band_error(client):
    """Verify clear error is returned when a required band is missing."""
    # Only 3 bands: B02, B03, B04 (missing B08)
    b_files = sorted(glob.glob("data/oscd100/**/aguasclaras/imgs_1/*B0[234]*.tif", recursive=True))[:3]
    a_files = sorted(glob.glob("data/oscd100/**/aguasclaras/imgs_2/*B0[2348]*.tif", recursive=True))

    if len(b_files) < 3 or len(a_files) < 4:
        pytest.skip("OSCD100 files not available")

    files = [("before_images", (os.path.basename(f), open(f, "rb"), "image/tiff")) for f in b_files] + \
            [("after_images", (os.path.basename(f), open(f, "rb"), "image/tiff")) for f in a_files]

    val_res = client.post("/upload/validate", files=files)
    assert val_res.status_code == 200
    data = val_res.json()
    assert data["valid"] is False
    assert any("B08" in err["message"] or "Near Infrared" in err["message"] for err in data["errors"])
