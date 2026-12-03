# ABIDE ASD/TD Classification Project

A college research project that evaluates machine-learning models for distinguishing autism spectrum disorder (ASD) and typically developing (TD) participants using ABIDE resting-state fMRI connectivity, with optional FreeSurfer T1 structural features.

**This is an educational research prototype, not a medical device or diagnostic tool.** Model estimates do not diagnose ASD and do not represent an individual's clinical probability.

## Web application architecture

```text
Next.js frontend (port 3000)
        ↓
FastAPI prediction API (port 8000)
        ↓
Saved calibrated SVM model
```

The web application accepts a compatible processed CC200 ROI time-series file, validates it, calculates functional-connectivity features, and returns an ASD-like or TD-like research estimate.

## Repository structure

```text
abide_asd/
├── api/                    # FastAPI prediction service and API tests
├── codes/                  # Original research, training, and evaluation scripts
├── data/                   # Local ABIDE data; excluded from Git
├── docs/                   # Architecture documentation
├── frontend/               # Next.js user interface
├── models/                 # Local trained model files; excluded from Git
├── outputs/                # Derived data and aggregate research outputs
├── results/                # Project-level result material
├── .github/workflows/      # GitHub Actions continuous integration
├── .gitignore
└── README.md
```

## What is included

- `frontend/`: Next.js research interface with upload, drag-and-drop, methodology, and results pages.
- `api/`: FastAPI service with `/health` and `/predict` endpoints.
- `codes/`: original data-building, training, evaluation, and legacy GUI scripts.
- `outputs/results/`: aggregate metrics, reports, and figures.
- `.github/workflows/ci.yml`: GitHub Actions workflow for frontend lint/build and API tests.
- `docs/architecture.md`: web-product architecture notes.

## What is intentionally excluded from Git

The repository `.gitignore` excludes:

- ABIDE participant-level data and phenotype tables;
- processed ROI time-series files;
- derived `.npz` and `.npy` feature matrices;
- trained `.joblib` and `.pt` model binaries;
- participant-level prediction outputs;
- local virtual environments, `.env` files, and Next.js build files.

These files must remain local or be shared only through an approved method that complies with ABIDE data terms.

# Run the modern local web application

## Prerequisites

- Node.js 20.9 or newer
- Python 3.12
- `uv` Python package manager
- Local saved model file:

```text
models/demo_cc200_svm.joblib
```

- A compatible processed CC200 ROI time-series file for prediction

## First-time setup

From the project root:

```bash
uv venv --python 3.12 .venv
source .venv/bin/activate

uv pip install --python .venv/bin/python -r api/requirements.txt

cd frontend
npm ci
cp .env.example .env.local
cd ..
```

The file `frontend/.env.local` should contain:

```env
NEXT_PUBLIC_API_BASE_URL=http://127.0.0.1:8000
```

Do not commit `.env.local`.

## Start the application

Open two terminals.

### Terminal 1: FastAPI backend

```bash
cd ~/code/project/abide_asd
source .venv/bin/activate
uvicorn api.app.main:app --reload --reload-dir api --port 8000
```

### Terminal 2: Next.js frontend

```bash
cd ~/code/project/abide_asd/frontend
npm run dev
```

Open:

```text
http://localhost:3000
```

FastAPI interactive documentation is available at:

```text
http://localhost:8000/docs
```

## Test the prediction workflow

Upload a processed CC200 ROI time-series file.

Accepted file types:

- `.1D`
- `.txt`
- `.csv`

Input requirements:

- time points in rows;
- exactly 200 CC200 ROI columns;
- at least 70 time points;
- numeric values only;
- maximum upload size: 20 MB.

The application does not accept raw `.nii` or `.nii.gz` MRI scans.

A local sample, when available, is:

```text
data/sample_timeseries/NYU_0050952_rois_cc200.1D
```

You can also test the API directly:

```bash
curl -X POST \
  -F "file=@data/sample_timeseries/NYU_0050952_rois_cc200.1D" \
  http://127.0.0.1:8000/predict
```

## Run checks

### Frontend

```bash
cd frontend
npm run lint
npm run build
```

### Backend tests

```bash
source .venv/bin/activate
python -m pytest api/tests -q
```

## Continuous integration

GitHub Actions runs automatically on pushes and pull requests.

It checks:

- Next.js linting;
- Next.js production build;
- FastAPI health endpoint tests;
- API input-validation tests.

# Research pipeline

## ABIDE data

The feature datasets are not included in a Git clone.

ABIDE access is available through the [ABIDE I project page](https://fcon_1000.projects.nitrc.org/indi/abide/abide_I.html). Registration with NITRC/INDI may be required. Follow the applicable ABIDE and PCP terms before downloading, using, or sharing data.

Do not commit participant data, phenotype records, raw MRI files, ROI time-series, feature matrices, model binaries, or participant-level predictions.

## Build fMRI connectivity features

The downloader retrieves CPAC filtered, no-global-signal-regression CC200 ROI time-series data.

```bash
python codes/download_pcp_timeseries.py
python codes/build_fmri_dataset.py
```

The feature dataset is written under:

```text
outputs/data/cc200_fmri/
```

## Build T1 features

The T1 builder requires FreeSurfer statistics for each subject.

```bash
python codes/build_t1_features.py \
  --subjects-dir /path/to/freesurfer_stats \
  --feature-set dong_hbm \
  --out-dir outputs/data/cc200_t1
```

The `dong_hbm` feature set produces the 1,417 regional T1 features used by multimodal experiments.

## Train and evaluate models

Run these commands from the project root:

```bash
python codes/tune_classifiers_site_cv.py
python codes/tune_population_gcn_site_cv.py
python codes/regularize_final_models.py
python codes/reduce_overfitting.py
python codes/test_compact_models.py
```

Outputs are written under:

```text
outputs/results/
```

## Train the web-demo model

The web API loads a saved calibrated SVM model from:

```text
models/demo_cc200_svm.joblib
```

To recreate that model, required feature datasets must be available locally:

```bash
python codes/train_demo_model.py
```

# Reported reference results

The reference fMRI RBF-SVM reported:

| Metric | Value |
|---|---:|
| NYU holdout accuracy | 76.6% |
| Balanced accuracy | 75.8% |
| AUC | 0.815 |
| Site-grouped development validation accuracy | approximately 63.7% |

The NYU holdout contains 175 participants.

Always report the evaluation setup with each metric. The NYU set was held out during the reported reference-model training, but it appears in other historical project analyses and should not be described as a completely untouched test set across the project's entire history.

# Legacy Python GUI

The original Python-served GUI remains available for comparison:

```bash
python codes/local_prediction_gui.py
```

Open:

```text
http://127.0.0.1:8765
```

The modern Next.js + FastAPI interface is the recommended local demonstration workflow.

# Data citation and use

Please cite the ABIDE consortium and the exact ABIDE/PCP derivatives used in the analysis.

A primary ABIDE I reference is:

> Di Martino et al. (2014). The Autism Brain Imaging Data Exchange: towards a large-scale evaluation of the intrinsic brain architecture in autism. *Molecular Psychiatry*, 19, 659–667. https://doi.org/10.1038/mp.2013.78

Follow ABIDE and PCP data-use terms, including their non-commercial research restrictions and acknowledgement requirements.