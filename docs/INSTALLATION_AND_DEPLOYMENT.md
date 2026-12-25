# Installation & Deployment Guide

## 1. Prerequisites
- Python 3.12+ (virtual environment recommended)
- Node.js 20+ and npm 10+
- Optional: NVIDIA GPU with CUDA 12.x for fast BiLSTM/DistilBERT training & inference (CPU fallback supported)

## 2. Backend Setup
```powershell
python -m venv .venv
.\.venv\Scripts\pip.exe install torch --index-url https://download.pytorch.org/whl/cu124
.\.venv\Scripts\pip.exe install -r requirements.txt
```

## 3. Reproducing the ML Pipeline
```powershell
.\.venv\Scripts\python.exe ml\prepare_data.py
.\.venv\Scripts\python.exe ml\train_traditional.py
.\.venv\Scripts\python.exe ml\train_bilstm.py
.\.venv\Scripts\python.exe ml\train_distilbert.py
.\.venv\Scripts\python.exe ml\evaluate_all.py
.\.venv\Scripts\python.exe ml\ablation_preprocessing.py
.\.venv\Scripts\python.exe ml\xai_analysis.py
.\.venv\Scripts\python.exe ml\generate_figures.py
```

## 4. Running the Web Application Locally
```powershell
# Terminal 1: FastAPI backend
.\.venv\Scripts\uvicorn.exe backend.main:app --host 127.0.0.1 --port 8000

# Terminal 2: React frontend
cd frontend
npm install
npm run dev
```
Open `http://localhost:5173`.

## 5. Production Deployment Notes
- Build static frontend assets with `cd frontend && npm run build` (`dist/`).
- Deploy the FastAPI backend on a GPU/CPU container platform (e.g., Hugging Face Spaces, Render, or Railway) with `uvicorn backend.main:app --host 0.0.0.0 --port $PORT`.
- No public deployment URL is claimed until live external hosting and credentials are provisioned and verified.
