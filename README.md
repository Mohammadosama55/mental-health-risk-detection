# StressLens — Explainable Stress-Related Language Detection Capstone

An independently implemented, reproducible AI research project comparing **four traditional machine learning models** (Logistic Regression, Calibrated Linear SVM, Multinomial Naive Bayes, Random Forest) and **two deep learning models** (BiLSTM with Attention Pooling, fine-tuned DistilBERT) on a leakage-resistant Dreaddit split, audited with **LIME** and **SHAP** explainable AI.

> **Non-Diagnostic Research Notice:** This system detects *stress-related language patterns* in social media-style text. It is **not** a clinical diagnostic tool and must not be used for medical assessment, employment screening, surveillance, or eligibility decisions.

## Project Structure
- `ml/`: Data preparation, preprocessing ablation, model training (6 models), unified evaluation, XAI auditing, and figure generation.
- `backend/`: FastAPI inference and research results server with zero-retention in-memory processing.
- `frontend/`: React + TypeScript + Tailwind CSS + Recharts web application (7 pages).
- `artifacts/`: Trained model checkpoints, JSON/CSV experimental results, and publication figures.
- `paper/`: Original IEEE-style academic research paper (`research_paper.md`, `research_paper.html`, `research_paper.pdf`, `references.bib`).
- `docs/`: Complete 15-part capstone documentation suite.
- `tests/`: Automated pytest API and model verification suite.

## Quick Start
```powershell
# 1. Backend API (from project root)
.\.venv\Scripts\uvicorn.exe backend.main:app --host 127.0.0.1 --port 8000

# 2. Frontend (from frontend/)
cd frontend
npm run dev
```
