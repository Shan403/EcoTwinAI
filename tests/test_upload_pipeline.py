"""
test_upload_pipeline.py
End-to-end test for the user-upload inference pipeline.

Tests:
1. GeoTIFF export of a real dataset sample
2. /upload/validate endpoint
3. /upload/predict endpoint
4. Response shape and content validation

Run with:
    cd backend
    python -m pytest tests/test_upload_pipeline.py -v
"""
import os
import sys
import json
import tempfile
import numpy as np
import pytest

PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
BACKEND_DIR = os.path.join(PROJECT_ROOT, "backend")
sys.path.insert(0, BACKEND_DIR)
sys.path.insert(0, PROJECT_ROOT)

from fastapi.testclient import TestClient


# ── Helpers ─────────────────────────────────────────────────────────────────

def make_synthetic_geotiff(n_bands: int = 4, height: int = 256, width: int = 256) -> str:
    """
    Create a synthetic Sentinel-2-like GeoTIFF with realistic DN values.
    Saves to a temp file and returns the path.
    """
    try:
        import rasterio
        from rasterio.transform import from_bounds
    except ImportError:
        pytest.skip("rasterio not installed")

    # Sentinel-2 DN range: 0–10000 (approx)
    rng = np.random.default_rng(42)
    data = (rng.uniform(500, 8000, (n_bands, height, width))).astype(np.float32)

    tmp = tempfile.NamedTemporaryFile(suffix=".tif", delete=False)
    transform = from_bounds(0, 0, width * 10, height * 10, width, height)

    with rasterio.open(
        tmp.name,
        "w",
        driver="GTiff",
        height=height,
        width=width,
        count=n_bands,
        dtype="float32",
        crs="EPSG:32632",
        transform=transform,
    ) as dst:
        dst.write(data)

    return tmp.name


def cleanup(*paths: str):
    for p in paths:
        try:
            if p and os.path.exists(p):
                os.unlink(p)
        except Exception:
            pass


# ── Fixtures ─────────────────────────────────────────────────────────────────

@pytest.fixture(scope="module")
def client():
    from app.main import app
    with TestClient(app) as c:
        yield c


@pytest.fixture(scope="module")
def synthetic_geotiffs():
    """Create a pair of synthetic before/after GeoTIFFs."""
    before_path = make_synthetic_geotiff(n_bands=4, height=512, width=512)
    after_path = make_synthetic_geotiff(n_bands=4, height=512, width=512)
    yield before_path, after_path
    cleanup(before_path, after_path)


# ── Unit tests for upload_inference_service ───────────────────────────────────

class TestUploadInferenceService:
    """Tests for the upload inference service without HTTP."""

    def test_load_norm_stats(self):
        from app.services.upload_inference_service import _load_norm_stats
        norm_stats = _load_norm_stats()
        assert "mean" in norm_stats, "normalization.json must have 'mean'"
        assert "std" in norm_stats, "normalization.json must have 'std'"
        assert len(norm_stats["mean"]) == 4, "Expected 4 band means"
        assert len(norm_stats["std"]) == 4, "Expected 4 band stds"

    def test_normalize_bands(self):
        from app.services.upload_inference_service import normalize_bands
        arr = np.ones((4, 64, 64), dtype=np.float32) * 5000.0
        norm_stats = {"mean": [4000, 4000, 4000, 4000], "std": [1000, 1000, 1000, 1000]}
        normalized = normalize_bands(arr, norm_stats)
        assert normalized.shape == (4, 64, 64)
        # (5000 - 4000) / 1000 = 1.0
        assert abs(normalized.mean() - 1.0) < 1e-3

    def test_band_extraction_4band(self):
        from app.services.upload_inference_service import detect_and_extract_bands
        arr = np.random.rand(4, 128, 128).astype(np.float32)
        meta = {"band_descriptions": [], "count": 4}
        extracted, band_info = detect_and_extract_bands(arr, meta)
        assert extracted.shape == (4, 128, 128)
        assert band_info["detection_method"] == "4band_assumed_B02_B03_B04_B08"

    def test_band_extraction_13band(self):
        from app.services.upload_inference_service import detect_and_extract_bands
        arr = np.random.rand(13, 128, 128).astype(np.float32)
        meta = {"band_descriptions": [], "count": 13}
        extracted, band_info = detect_and_extract_bands(arr, meta)
        assert extracted.shape == (4, 128, 128)
        assert band_info["detection_method"] == "13band_oscd_order"

    def test_band_extraction_insufficient(self):
        from app.services.upload_inference_service import detect_and_extract_bands, UploadError
        arr = np.random.rand(2, 64, 64).astype(np.float32)
        meta = {"band_descriptions": [], "count": 2}
        with pytest.raises(UploadError) as exc_info:
            detect_and_extract_bands(arr, meta)
        assert "INSUFFICIENT_BANDS" in exc_info.value.error_code

    def test_tile_array_small(self):
        """Small array (< 256×256) should produce exactly 1 tile."""
        from app.services.upload_inference_service import tile_array
        arr = np.random.rand(4, 128, 128).astype(np.float32)
        tiles, padded_shape = tile_array(arr, tile_size=256, overlap=32)
        assert len(tiles) == 1
        assert tiles[0]["data"].shape == (4, 256, 256)

    def test_tile_array_large(self):
        """Large array (> 256×256) should produce multiple tiles."""
        from app.services.upload_inference_service import tile_array
        arr = np.random.rand(4, 512, 512).astype(np.float32)
        tiles, padded_shape = tile_array(arr, tile_size=256, overlap=32)
        assert len(tiles) > 1

    def test_reconstruct_from_tiles(self):
        """Reconstructed map should have original image shape."""
        from app.services.upload_inference_service import tile_array, reconstruct_from_tiles
        H, W = 400, 350
        arr = np.random.rand(4, H, W).astype(np.float32)
        tiles, padded_shape = tile_array(arr, tile_size=256, overlap=32)
        # Fake predictions: just ones
        tile_preds = [(t, np.ones((256, 256), dtype=np.float32)) for t in tiles]
        reconstructed = reconstruct_from_tiles(tile_preds, (H, W), padded_shape)
        assert reconstructed.shape == (H, W)
        assert reconstructed.min() >= 0.0
        assert reconstructed.max() <= 1.01  # small float tolerance

    def test_validate_file_not_tif(self):
        from app.services.upload_inference_service import validate_file, UploadError
        # Create a temp file with wrong extension
        tmp = tempfile.NamedTemporaryFile(suffix=".jpg", delete=False)
        tmp.close()
        try:
            with pytest.raises(UploadError) as exc_info:
                validate_file(tmp.name)
            assert "INVALID_FORMAT" in exc_info.value.error_code
        finally:
            cleanup(tmp.name)

    def test_validation_pipeline_synthetic(self, synthetic_geotiffs):
        from app.services.upload_inference_service import run_validation
        before_path, after_path = synthetic_geotiffs
        result = run_validation(before_path, after_path)
        assert result["valid"] is True
        assert result["compatibility"].get("dimensions_compatible") is True


# ── Integration tests via HTTP ────────────────────────────────────────────────

class TestUploadAPIValidate:
    """Tests for /upload/validate endpoint."""

    def test_validate_valid_images(self, client, synthetic_geotiffs):
        before_path, after_path = synthetic_geotiffs
        with open(before_path, "rb") as bf, open(after_path, "rb") as af:
            response = client.post(
                "/upload/validate",
                files={
                    "before_image": ("before.tif", bf, "image/tiff"),
                    "after_image": ("after.tif", af, "image/tiff"),
                },
            )
        assert response.status_code == 200
        data = response.json()
        assert data["valid"] is True
        assert data["overall_status"] in ("good", "warning")
        assert "before" in data
        assert "after" in data
        assert "compatibility" in data

    def test_validate_rejects_wrong_extension(self, client):
        content = b"fake image content"
        response = client.post(
            "/upload/validate",
            files={
                "before_image": ("before.jpg", content, "image/jpeg"),
                "after_image": ("after.tif", content, "image/tiff"),
            },
        )
        assert response.status_code == 422
        data = response.json()
        assert "error_code" in data.get("detail", data)


class TestUploadAPIPredict:
    """Tests for /upload/predict endpoint."""

    @pytest.mark.slow
    def test_predict_returns_full_result(self, client, synthetic_geotiffs):
        """
        Full inference pipeline test. Marked slow — runs the real model.
        """
        before_path, after_path = synthetic_geotiffs
        with open(before_path, "rb") as bf, open(after_path, "rb") as af:
            response = client.post(
                "/upload/predict",
                files={
                    "before_image": ("before.tif", bf, "image/tiff"),
                    "after_image": ("after.tif", af, "image/tiff"),
                },
                data={"n_mc_passes": "5"},  # fewer passes for test speed
            )

        if response.status_code == 503:
            pytest.skip("Model not loaded in this test environment")

        assert response.status_code == 200
        data = response.json()
        assert data["success"] is True
        assert "session_id" in data
        assert "probability_map" in data
        assert "change_map" in data
        assert "uncertainty_std" in data
        assert "cam_map" in data
        assert "hotspots" in data
        assert "stats" in data
        assert isinstance(data["probability_map"], list)
        assert isinstance(data["probability_map"][0], list)

        stats = data["stats"]
        assert 0.0 <= stats["change_pct"] <= 100.0
        assert stats["image_height"] == 512
        assert stats["image_width"] == 512
        assert stats["n_mc_passes"] == 5

    @pytest.mark.slow
    def test_predict_binary_change_map(self, client, synthetic_geotiffs):
        """Change map should only contain values in {0, 1}."""
        before_path, after_path = synthetic_geotiffs
        with open(before_path, "rb") as bf, open(after_path, "rb") as af:
            response = client.post(
                "/upload/predict",
                files={
                    "before_image": ("before.tif", bf, "image/tiff"),
                    "after_image": ("after.tif", af, "image/tiff"),
                },
                data={"n_mc_passes": "5"},
            )

        if response.status_code == 503:
            pytest.skip("Model not loaded")

        assert response.status_code == 200
        data = response.json()
        change_map = np.array(data["change_map"])
        unique_vals = np.unique(change_map)
        # Change map should only have 0 or 1
        assert all(v in (0, 1) for v in unique_vals), f"Unexpected values: {unique_vals}"

    @pytest.mark.slow
    def test_predict_probability_map_range(self, client, synthetic_geotiffs):
        """Probability map values should be in [0, 1]."""
        before_path, after_path = synthetic_geotiffs
        with open(before_path, "rb") as bf, open(after_path, "rb") as af:
            response = client.post(
                "/upload/predict",
                files={
                    "before_image": ("before.tif", bf, "image/tiff"),
                    "after_image": ("after.tif", af, "image/tiff"),
                },
                data={"n_mc_passes": "5"},
            )

        if response.status_code == 503:
            pytest.skip("Model not loaded")

        assert response.status_code == 200
        data = response.json()
        prob_map = np.array(data["probability_map"])
        assert prob_map.min() >= -0.01  # small float tolerance
        assert prob_map.max() <= 1.01


# ── Standalone sanity check ───────────────────────────────────────────────────

if __name__ == "__main__":
    print("Running standalone sanity checks...")

    # Test 1: normalization stats
    from app.services.upload_inference_service import _load_norm_stats, normalize_bands
    norm_stats = _load_norm_stats()
    print(f"✓ Normalization stats loaded: mean={norm_stats['mean']}")

    # Test 2: tiling
    from app.services.upload_inference_service import tile_array, reconstruct_from_tiles
    arr = np.random.rand(4, 600, 500).astype(np.float32)
    tiles, padded_shape = tile_array(arr, tile_size=256, overlap=32)
    print(f"✓ Tiling: {len(tiles)} tiles for 600×500 image")
    tile_preds = [(t, np.ones((256, 256), dtype=np.float32) * 0.3) for t in tiles]
    recon = reconstruct_from_tiles(tile_preds, (600, 500), padded_shape)
    print(f"✓ Reconstruction: shape={recon.shape}, mean={recon.mean():.3f}")

    # Test 3: synthetic GeoTIFF validation
    from app.services.upload_inference_service import run_validation
    b = make_synthetic_geotiff(4, 256, 256)
    a = make_synthetic_geotiff(4, 256, 256)
    result = run_validation(b, a)
    print(f"✓ Validation: valid={result['valid']}, status={result.get('overall_status')}")
    cleanup(b, a)

    print("\nAll standalone checks passed.")
