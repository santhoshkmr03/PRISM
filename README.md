# PRISM

PRISM is an experimental handwriting screening tool for professional review. It estimates handwriting neuromotor risk patterns and is **not** a clinical diagnostic instrument; a qualified professional is responsible for formal assessment.

## Model Architecture

- **Primary Backbone:** ConvNeXt-Tiny (`768`-dimensional patch embeddings, LayerNorm).
- **Fallback Backbone:** ResNet-50 (`2048`-dimensional patch embeddings), used only when no ConvNeXt-Tiny checkpoints are present or when explicitly requested.
- **Aggregation:** Attention-based Multiple Instance Learning (`AttentionMIL`, projection dim `128`) over overlapping `224x224` patches (stride `112`) extracted from `512x512` padded grayscale page specimens.
- **Ensemble & Classification:** Five-fold grouped cross-validation ensemble (`convnext_fold0_best.pt` – `convnext_fold4_best.pt`) with probability averaging, uncertainty band (`std`, `low`, `high`, `spread`), and binary screening threshold `0.50` (`Elevated Risk` / `Typical`).
- **Explainability:**
  - Attention MIL patch salience overlay.
  - Ensemble Grad-CAM targeting positive contributions to the average ensemble score.
  - Integrated Gradients stroke attribution (with contour-based stroke segmentation and ink mass fraction).

## Repository Structure

```text
PRISM/
├── src/
│   ├── config.py             # Paths, env overrides, and hyperparameters
│   ├── preprocess.py         # Grayscale, D2 invert, ruling-line removal, pad-resize, augment, patches
│   ├── data_loaders.py       # Manifest validation, PageDataset, GroupKFold splits
│   ├── model_page.py         # PatchEncoder (ConvNeXt-Tiny / ResNet-50), AttentionMIL, PageModel
│   ├── train.py              # 5-fold training entry point (`python -m src.train`)
│   ├── evaluate.py           # Fold evaluation, shortcut check, held-out D3 ensemble eval
│   ├── explain_ig.py         # Integrated Gradients & ink-mask attribution utilities
│   ├── screening_engine.py   # Production 5-fold inference, Grad-CAM, and stroke IG engine
│   ├── infer.py              # CLI inference entry point (`python -m src.infer`)
│   ├── report_generator.py   # ReportLab PDF screening summary generator
│   ├── download_weights.py   # Optional checkpoint downloader (`PRISM_WEIGHTS_BASE_URL`)
│   ├── auth.py               # Supabase Auth bearer-token verification
│   └── api.py                # FastAPI REST service
├── colab/
│   ├── build_notebook.py     # Generates Colab notebook directly from `src/`
│   ├── Dyslexia_Screening_Colab.ipynb
│   ├── run_comparative_ablation.py
│   └── README.md
├── supabase/
│   ├── schema.sql            # Authoritative schema (`profiles`, `screenings`) and RLS policies
│   ├── migrations/           # Existing-database binary-contract migration
│   └── tests/                # PostgreSQL RLS owner-isolation test
├── tests/                    # Pytest suite (API, auth, Grad-CAM, IG, model & training smoke tests)
├── frontend-new/             # Active HTML/CSS/JS + Vite frontend
├── frontend/                 # Legacy React reference frontend (preserved intact)
├── requirements.txt          # Backend & inference dependencies
├── requirements-train.txt    # Training & evaluation dependencies
└── requirements-dev.txt      # Testing & development dependencies
```

## Preprocessing Pipeline

1. RGB load and grayscale float `[0, 1]` conversion.
2. White-ink-on-black inversion (`D2` dataset in training, or `mean < 0.35` auto-detection in inference).
3. Horizontal ruling-line removal (`REMOVE_RULES=True`, morphological opening with horizontal kernel `50` and vertical thinness filter `<= 5 px`).
4. Aspect-preserving resize with mean-fill padding to `512x512`.
5. Training-only flip-free augmentation (`±5°` rotation, `0.9–1.1` scale, brightness/contrast jitter).
6. Per-page z-score contrast normalization and overlapping `224x224` patch extraction (`stride=112`).

## Installation

Use Python 3.10+ and Node 22.12+ with platform-compatible PyTorch/TorchVision builds.

```powershell
# Backend & inference only
python -m pip install -r requirements.txt

# Training & evaluation
python -m pip install -r requirements-train.txt

# Development & test suite
python -m pip install -r requirements-dev.txt
```

## Training, Evaluation & CLI Inference

Supply `data/manifests/manifest_clean.csv` and raw images under `data/raw/` (or set `PRISM_PROJECT_ROOT` / `PRISM_DATA_ROOT` / `PRISM_OUTPUT_DIR`):

```powershell
# Train 5-fold ConvNeXt-Tiny + Attention MIL
python -m src.train --backbone convnext_tiny

# Evaluate CV folds, background shortcut check, and held-out D3 ensemble
python -m src.evaluate --backbone convnext_tiny

# Run CLI inference on one image (with optional PDF report)
python -m src.infer --image path/to/handwriting.png --backbone convnext_tiny --pdf outputs/reports/result.pdf
```

For GPU training on Google Colab, see [colab/README.md](colab/README.md).

## Run Locally (API + Frontend)

Place trained checkpoints (`convnext_fold0_best.pt` – `convnext_fold4_best.pt`) under `outputs/checkpoints/`. Weights load lazily on the first inference request.

```powershell
$env:SUPABASE_URL = 'https://your-project.supabase.co'
$env:SUPABASE_PUBLISHABLE_KEY = 'your-publishable-or-legacy-anon-key'
python -m uvicorn src.api:app --host 127.0.0.1 --port 8000 --reload --reload-dir src
```

In another terminal:

```powershell
Set-Location frontend-new
npm ci
Copy-Item .env.example .env
# Set VITE_API_URL, VITE_SUPABASE_URL, and VITE_SUPABASE_ANON_KEY in .env
npm run dev
```

Open `http://127.0.0.1:5173/`.

## API Endpoints

| Endpoint | Auth | Purpose |
| --- | --- | --- |
| `GET /health` | Public | Service and compute device status. |
| `GET /docs` | Public | Interactive OpenAPI documentation. |
| `POST /api/v1/screen` | Bearer JWT | Experimental screening score, fold spread, and explanation overlays. |
| `POST /api/v1/report` | Bearer JWT | Reruns screening on submitted image and returns a PDF summary. |
| `POST /api/v1/screen-letters-ig` | Bearer JWT | Contour character segmentation and stroke IG attribution. |
| `POST /predict` | Bearer JWT | Legacy compatibility endpoint. |

## Verification and Deployment

Run Python tests from the repository root (`python -m pytest -q`) and frontend checks inside `frontend-new/` (`npm run lint`, `npm test`, `npm run build`, `npm run test:e2e`, `npm run test:production`).

For Supabase setup and production deployment details, see [frontend-new/README.md](frontend-new/README.md) and [frontend-new/VERIFICATION.md](frontend-new/VERIFICATION.md).
