"""
main.py
FastAPI application entry point for EcoTwin-XAI backend.

Endpoints:
  GET  /health           → server health check
  GET  /dataset/status   → dataset availability and stats
  GET  /model/info       → model metadata and validation metrics
  GET  /experiments      → experiment results from JSON files
  POST /predict          → change detection inference
  POST /predict/uncertainty → MC Dropout uncertainty
  POST /explain          → Grad-CAM explanation
  POST /hotspots         → hotspot detection and priority scoring
  POST /scenario         → model-level sensitivity simulation
"""
import os
import sys
import json
from contextlib import asynccontextmanager

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse

PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
sys.path.insert(0, os.path.join(PROJECT_ROOT, "backend"))
sys.path.insert(0, PROJECT_ROOT)

from app.routes.predict import router as predict_router
from app.routes.upload import router as upload_router
from app.services.model_service import get_model_service


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Load model at startup."""
    print("[Startup] Loading EcoTwin-XAI model and datasets...")
    svc = get_model_service()
    if svc.loaded:
        print("[Startup] Model loaded successfully.")
    else:
        print(f"[Startup] WARNING: Model load failed: {svc.load_error}")
    yield
    print("[Shutdown] EcoTwin-XAI shutting down.")


app = FastAPI(
    title="EcoTwin-XAI API",
    description=(
        "Explainable, uncertainty-aware satellite change detection platform. "
        "Built on OSCD Sentinel-2 imagery with Siamese U-Net, Grad-CAM, MC Dropout, "
        "hotspot detection, and model-level sensitivity simulation."
    ),
    version="1.0.0",
    lifespan=lifespan,
)

# CORS — allow Next.js frontend (localhost:3000)
app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:3000", "http://127.0.0.1:3000", "*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Include routers
app.include_router(predict_router, tags=["Inference"])
app.include_router(upload_router, tags=["Upload Inference"])


# ── Health & info endpoints ──────────────────────────────────────────────────

@app.get("/health", tags=["System"])
async def health():
    """Server health check."""
    import datetime
    svc = get_model_service()
    return {
        "status": "ok",
        "model_loaded": svc.loaded,
        "model_error": svc.load_error,
        "timestamp": datetime.datetime.now().isoformat(),
    }


@app.get("/dataset/status", tags=["System"])
async def dataset_status():
    """Dataset availability and statistics."""
    svc = get_model_service()
    return svc.get_dataset_status()


@app.get("/model/info", tags=["System"])
async def model_info():
    """Model metadata, validation metrics, and configuration."""
    svc = get_model_service()
    return svc.get_model_info()


@app.get("/experiments", tags=["Research"])
async def get_experiments():
    """
    Return all experiment results from JSON files.
    If not yet evaluated, returns 'Not evaluated yet.' for missing metrics.
    """
    svc = get_model_service()
    experiments = svc.get_experiments()

    # Add placeholder text for missing results (never fabricate numbers)
    if "final_metrics" not in experiments:
        experiments["final_metrics"] = {
            "note": "Not evaluated yet. Run evaluate.py first.",
            "split": "test",
        }
    if "training_history" not in experiments:
        experiments["training_history"] = {
            "note": "Not evaluated yet. Run train.py first.",
        }
    if "calibration" not in experiments:
        experiments["calibration"] = {
            "note": "Not evaluated yet. Run evaluate.py first.",
        }

    return experiments


@app.get("/", tags=["System"])
async def root():
    return {
        "product": "EcoTwin-XAI",
        "description": "Explainable Uncertainty-Aware Satellite Change Detection Platform",
        "version": "1.0.0",
        "docs": "/docs",
    }
