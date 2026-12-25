# System Architecture Documentation

```mermaid
flowchart LR
  subgraph Data["Data Layer"]
    HF["Dreaddit (HF Hub)"] --> PREP["ml/prepare_data.py\n(Dedup + GroupShuffleSplit)"]
    PREP --> SPLITS["data/processed/\ntrain / val / test + manifest"]
  end

  subgraph Train["Training & Audit Pipeline"]
    SPLITS --> TRAD["train_traditional.py\n(LogReg, SVM, MNB, RF)"]
    SPLITS --> BILSTM["train_bilstm.py\n(PyTorch CUDA, 3 seeds)"]
    SPLITS --> DB["train_distilbert.py\n(HF DistilBERT FP16, 3 seeds)"]
    TRAD --> EVAL["evaluate_all.py\n(CI95, McNemar, Errors)"]
    BILSTM --> EVAL
    DB --> EVAL
    EVAL --> XAI["xai_analysis.py\n(LIME, SHAP, Faithfulness)"]
    EVAL --> FIGS["generate_figures.py"]
  end

  subgraph App["Web Application"]
    API["FastAPI Backend\n(Zero-retention RAM inference)"]
    UI["React + Vite + TS + Tailwind\n(7 Interactive Pages)"]
    UI <-->|REST JSON /api/*| API
  end

  TRAD --> API
  BILSTM --> API
  DB --> API
  EVAL --> API
  XAI --> API
```

## Key Architectural Decisions
- **Shared preprocessing contract:** `ml/preprocessing.py` is imported identically by both training scripts and the FastAPI server, eliminating train/serve skew.
- **In-memory zero-retention API:** FastAPI accepts text via POST `/api/predict`, computes logits and optional LIME/SHAP perturbations in memory, and discards the text upon returning the response.
- **Single source of truth for metrics:** Both the frontend dashboards and the research paper figures/tables read directly from `artifacts/results/*.json`.
