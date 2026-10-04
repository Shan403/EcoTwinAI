"""
test_api.py
Automated test suite for EcoTwin-XAI FastAPI backend endpoints.
Verifies response schemas, status codes, and edge case handling.
"""

import os
import sys
from fastapi.testclient import TestClient

PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
sys.path.insert(0, os.path.join(PROJECT_ROOT, "backend"))
sys.path.insert(0, PROJECT_ROOT)

from app.main import app

client = TestClient(app)


def test_health_check():
    """Verify health endpoint returns status ok."""
    response = client.get("/health")
    assert response.status_code == 200
    data = response.json()
    assert data["status"] == "ok"
    assert "timestamp" in data


def test_dataset_status():
    """Verify dataset status endpoint."""
    response = client.get("/dataset/status")
    assert response.status_code == 200
    data = response.json()
    assert "available" in data
    assert "bands" in data
    assert "n_train" in data


def test_model_info():
    """Verify model metadata endpoint."""
    response = client.get("/model/info")
    assert response.status_code == 200
    data = response.json()
    assert "model_name" in data
    assert "bands" in data
    assert "n_params" in data


def test_experiments():
    """Verify experiments endpoint."""
    response = client.get("/experiments")
    assert response.status_code == 200
    data = response.json()
    assert isinstance(data, dict)


def test_predict_endpoint():
    """Verify predict endpoint handles valid sample index."""
    payload = {
        "sample_index": 0,
        "split": "test",
        "threshold": 0.5,
    }
    response = client.post("/predict", json=payload)
    assert response.status_code == 200
    data = response.json()
    assert "probability_map" in data
    assert "change_map" in data
    assert "stats" in data
    assert data["stats"]["total_pixels"] > 0


def test_uncertainty_endpoint():
    """Verify Monte Carlo dropout uncertainty endpoint."""
    payload = {
        "sample_index": 0,
        "split": "test",
        "n_passes": 5,
        "uncertainty_threshold": 0.1,
    }
    response = client.post("/predict/uncertainty", json=payload)
    assert response.status_code == 200
    data = response.json()
    assert "mean_prob" in data
    assert "uncertainty_std" in data
    assert "reliable_change" in data
    assert data["n_passes"] == 5


def test_explain_endpoint():
    """Verify Grad-CAM saliency explanation endpoint."""
    payload = {
        "sample_index": 0,
        "split": "test",
    }
    response = client.post("/explain", json=payload)
    assert response.status_code == 200
    data = response.json()
    assert "cam_map" in data
    assert "prediction_map" in data
    assert "caveat" in data


def test_hotspots_endpoint():
    """Verify spatial hotspot clustering and ranking endpoint."""
    payload = {
        "sample_index": 0,
        "split": "test",
        "min_area_pixels": 5,
    }
    response = client.post("/hotspots", json=payload)
    assert response.status_code == 200
    data = response.json()
    assert "hotspots" in data
    assert "n_hotspots" in data
    assert "stats" in data


def test_scenario_endpoint():
    """Verify counterfactual sensitivity stress test endpoint."""
    payload = {
        "sample_index": 0,
        "split": "test",
        "pressure_pct": 100.0,
        "scenario_type": "spectral_shift",
    }
    response = client.post("/scenario", json=payload)
    assert response.status_code == 200
    data = response.json()
    assert "baseline_change_pct" in data
    assert "scenario_change_pct" in data
    assert "delta_change_pct" in data
    assert "diff_map" in data
    assert "disclaimer" in data


def test_invalid_scenario_type():
    """Verify invalid scenario returns error or fallback."""
    payload = {
        "sample_index": 0,
        "split": "test",
        "scenario_type": "invalid_covariate_type",
    }
    response = client.post("/scenario", json=payload)
    # Should either succeed with fallback or reject gracefully
    assert response.status_code in (200, 400, 422)


if __name__ == "__main__":
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    print("=" * 60)
    print("ECOTWIN-XAI FASTAPI BACKEND TEST SUITE")
    print("=" * 60)
    tests = [
        ("Health Check", test_health_check),
        ("Dataset Status", test_dataset_status),
        ("Model Info", test_model_info),
        ("Experiments Data", test_experiments),
        ("Predict Endpoint", test_predict_endpoint),
        ("Uncertainty Endpoint", test_uncertainty_endpoint),
        ("Explain / Grad-CAM", test_explain_endpoint),
        ("Hotspots / Conservation Ranking", test_hotspots_endpoint),
        ("Scenario Lab Sensitivity", test_scenario_endpoint),
        ("Invalid Scenario Handling", test_invalid_scenario_type),
    ]
    all_passed = True
    for name, fn in tests:
        try:
            fn()
            print(f"  [PASS]: {name}")
        except Exception as e:
            print(f"  [FAIL]: {name} -> {e}")
            all_passed = False

    print("=" * 60)
    if all_passed:
        print("ALL 10 ENDPOINT TESTS PASSED SUCCESSFULLY!")
        sys.exit(0)
    else:
        print("SOME TESTS FAILED!")
        sys.exit(1)
