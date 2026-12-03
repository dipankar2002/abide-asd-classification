# Web Product Architecture

## Goal

Create a polished Next.js interface for the ABIDE ASD/TD research project while keeping the established Python machine-learning model and preprocessing logic.

## Structure

- `frontend/`: Next.js user interface.
- `api/`: FastAPI backend for model inference.
- `codes/`: original training, evaluation, and research scripts.
- `models/`: local saved model files; excluded from Git.
- `data/`: local ABIDE data; excluded from Git.

## Data flow

Processed CC200 ROI time-series file
→ Next.js upload interface
→ FastAPI `/predict` endpoint
→ Python feature extraction and saved SVM model
→ JSON prediction result
→ Next.js result screen

## Safety

The application is an educational research prototype. It must not provide a clinical diagnosis, store uploaded files, or expose ABIDE participant data or trained model binaries in Git.