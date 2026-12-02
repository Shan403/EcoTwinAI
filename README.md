# EcoTwinAI (EcoTwin-XAI)

EcoTwin-XAI is a full-stack satellite change detection and land-use analysis application built around Sentinel-2 imagery. Given a pair of "before" and "after" satellite captures of the same area, it highlights where land cover or urban development has changed, estimates how confident the model is in those predictions, and translates raw pixel masks into practical planning insights.

Instead of returning an opaque black-box mask, the platform pairs a Siamese U-Net detector with Grad-CAM spatial attribution, Monte Carlo Dropout uncertainty maps, hotspot clustering, and interactive sensitivity scenarios inside a web dashboard.

## What It Does

- **Bi-temporal change detection**: Compares 4-band Sentinel-2 imagery (`B02`, `B03`, `B04`, `B08`) from two timestamps using a Siamese U-Net (`best_model.pth`) to detect structural and land-cover changes.
- **Explainability & confidence**: Generates Grad-CAM heatmaps to show which regions drove a prediction, alongside pixel-level uncertainty estimates via MC Dropout.
- **Hotspot clustering & recommendations**: Groups detected changes into ranked spatial hotspots and produces residential, commercial, and infrastructure suitability guidance.
- **What-if scenario simulation**: Lets you adjust model sensitivity and threshold parameters to see how detected change areas and hotspots respond.
- **Multi-band GeoTIFF uploads**: Supports uploading individual single-band `.tif`/`.tiff` files for custom before/after scenes, as well as exploring built-in Onera Satellite Change Detection (OSCD) samples.

## Model Performance (OSCD Test Split)

Evaluated on the OSCD test split using 4 Sentinel-2 bands (`B02`, `B03`, `B04`, `B08`) at threshold `0.47` (stored in `experiments/results/final_metrics.json`):

| Metric | Score |
| :--- | :--- |
| Overall Accuracy | 95.84% |
| Precision | 91.18% |
| Recall | 92.65% |
| F1-Score | 0.9191 |
| IoU | 0.9024 |

## Project Structure

```text
ecotwin-xai/
├── backend/
│   ├── app/
│   │   ├── main.py              # FastAPI entrypoint, health, dataset, and model info routes
│   │   ├── routes/              # Prediction (/predict, /explain, /hotspots, /scenario) & /upload routes
│   │   ├── schemas/             # Pydantic request and response models
│   │   └── services/            # Model loading, tiled inference, and band stacking
│   ├── ml/
│   │   ├── datasets/            # OSCD dataset loaders and band normalization
│   │   ├── evaluation/          # Metrics, calibration, and hotspot extraction
│   │   ├── explainability/      # Grad-CAM and explanation engine
│   │   ├── models/              # Siamese U-Net and baseline architectures
│   │   ├── recommendations/     # Land-use & infrastructure advisory logic
│   │   ├── scenarios/           # Counterfactual and future outlook simulations
│   │   ├── training/            # Loss functions and training helpers
│   │   └── uncertainty/         # MC Dropout uncertainty estimation
│   ├── scripts/                 # Training, evaluation, dataset setup, and smoke test scripts
│   ├── tests/                   # Backend API tests
│   └── requirements.txt
├── frontend/
│   ├── app/                     # Next.js App Router pages and global styles
│   ├── components/              # Dashboard, map explorer, upload flow, results, and scenario lab
│   ├── lib/api.ts               # Typed API client targeting the FastAPI backend
│   └── package.json
├── experiments/
│   ├── checkpoints/             # Trained weights (best_model.pth) and model_config.json
│   ├── figures/                 # Training curves, reliability diagrams, and error analysis plots
│   └── results/                 # Saved JSON evaluation metrics, calibration, and thresholds
└── tests/                       # Upload pipeline integration tests
```

## Getting Started

### Prerequisites

- Python 3.10+
- Node.js 18+ and npm

### 1. Start the Backend

```bash
cd backend
python -m venv venv

# Windows
.\venv\Scripts\activate
# Linux / macOS
source venv/bin/activate

pip install -r requirements.txt
python -m uvicorn app.main:app --host 127.0.0.1 --port 8000
```

Once started, interactive API docs are available locally at `/docs` and `/redoc` on port `8000`.

### 2. Start the Frontend

In a separate terminal:

```bash
cd frontend
npm install
npm run dev
```

Open `http://localhost:3000` in your browser. By default, the frontend connects to the backend at `http://localhost:8000` (configurable via `NEXT_PUBLIC_API_URL`).

## Running Tests

```bash
# Backend unit and API tests
pytest backend/tests/ -v

# Multi-TIFF upload pipeline check
python tests/test_multi_tiff_upload.py
```

## Main API Endpoints

### System & Dataset
- `GET /health` — Server status and whether the model loaded cleanly
- `GET /dataset/status` — OSCD split counts and band availability
- `GET /model/info` — Model metadata, bands, and validation metrics
- `GET /experiments` — Saved evaluation metrics, calibration, and training history

### Dataset Inference
- `POST /predict` — Run change detection on a dataset sample
- `POST /predict/uncertainty` — Estimate prediction uncertainty with MC Dropout
- `POST /explain` — Generate Grad-CAM attribution overlays
- `POST /hotspots` — Extract and score spatial change hotspots
- `POST /scenario` — Simulate threshold and sensitivity scenarios

### Custom GeoTIFF Upload (`/upload`)
- `POST /upload/validate` — Validate uploaded single-band Sentinel-2 `.tif`/`.tiff` files
- `POST /upload/predict` — Run tiled inference on uploaded before/after bands
- `POST /upload/full_assessment` — Run change detection, uncertainty, Grad-CAM, and planning recommendations together
- `POST /upload/scenario` — Run scenario analysis on an uploaded session

## License

Released under the MIT License. See `LICENSE` for details.
