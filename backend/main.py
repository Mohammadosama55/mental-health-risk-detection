"""FastAPI backend serving all 6 trained models, live LIME/SHAP explanations, and verified research outputs.

Privacy safeguard: Submitted user text is processed strictly in memory and is NEVER written to disk or logged.
Safety safeguard: All outputs are non-diagnostic indicators of stress-related language patterns.
"""

import json
import math
import re
import sys
import time
from contextlib import asynccontextmanager
from pathlib import Path

import joblib
import numpy as np
import shap
import torch
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from lime.lime_text import LimeTextExplainer
from transformers import AutoModelForSequenceClassification, AutoTokenizer

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from backend.schemas import AttributionItem, PredictionResult, PredictRequest
from ml.config import (
    LABEL_NAMES,
    MODEL_DISPLAY_NAMES,
    MODEL_FAMILY,
    MODEL_IDS,
    MODELS_DIR,
    PROCESSED_DATA_DIR,
    RESULTS_DIR,
)
from ml.preprocessing import clean_text
from ml.train_bilstm import BiLSTMClassifier, tokenize_simple

DISCLAIMER = (
    "Research & Educational Tool Only — NOT a medical or psychiatric diagnosis. "
    "This system detects stress-related language patterns in text similar to the Dreaddit corpus. "
    "It must not be used for clinical assessment, employment, surveillance, or eligibility decisions."
)
PRIVACY_NOTICE = (
    "Zero-retention processing: Your submitted text is analyzed strictly in memory and is never "
    "stored, logged, or shared."
)


class ModelRegistry:
    def __init__(self):
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.traditional: dict = {}
        self.bilstm_model = None
        self.bilstm_vocab = None
        self.bilstm_max_len = 160
        self.distilbert_model = None
        self.distilbert_tokenizer = None
        self.lime_explainer = LimeTextExplainer(class_names=["No Stress", "Stress"], random_state=42)
        self.loaded_models: list[str] = []

    def load_all(self) -> None:
        # Traditional ML models 1-4
        for mid in ["logistic_regression", "svm", "multinomial_nb", "random_forest"]:
            p = MODELS_DIR / f"{mid}.joblib"
            if p.exists():
                self.traditional[mid] = joblib.load(p)
                self.loaded_models.append(mid)

        # Model 5: BiLSTM
        bilstm_path = MODELS_DIR / "bilstm" / "bilstm_best.pt"
        if bilstm_path.exists():
            ckpt = torch.load(bilstm_path, map_location=self.device, weights_only=False)
            cfg = ckpt["config"]
            self.bilstm_vocab = ckpt["vocab_word2idx"]
            self.bilstm_max_len = cfg["max_len"]
            m = BiLSTMClassifier(
                vocab_size=ckpt["vocab_size"],
                embed_dim=cfg["embed_dim"],
                hidden_dim=cfg["hidden_dim"],
                num_layers=cfg["num_layers"],
                dropout=cfg["dropout"],
            ).to(self.device)
            m.load_state_dict(ckpt["state_dict"])
            m.eval()
            self.bilstm_model = m
            self.loaded_models.append("bilstm")

        # Model 6: DistilBERT
        db_dir = MODELS_DIR / "distilbert"
        if (db_dir / "config.json").exists():
            self.distilbert_tokenizer = AutoTokenizer.from_pretrained(db_dir, local_files_only=True)
            m = AutoModelForSequenceClassification.from_pretrained(db_dir, local_files_only=True).to(self.device)
            m.config.use_kernels = False
            if hasattr(m, "set_use_kernels"):
                m.set_use_kernels(False)
            m.eval()
            self.distilbert_model = m
            self.loaded_models.append("distilbert")

    def predict_proba_batch(self, model_id: str, texts: list[str]) -> np.ndarray:
        cleaned = [clean_text(str(t), "minimal") for t in texts]
        if model_id in self.traditional:
            return self.traditional[model_id].predict_proba(cleaned)

        if model_id == "bilstm":
            if self.bilstm_model is None:
                raise HTTPException(status_code=503, detail="BiLSTM checkpoint not loaded.")
            arr = []
            for t in cleaned:
                ids = [self.bilstm_vocab.get(tok, 1) for tok in tokenize_simple(t)[: self.bilstm_max_len]]
                if len(ids) < self.bilstm_max_len:
                    ids.extend([0] * (self.bilstm_max_len - len(ids)))
                arr.append(ids)
            out = []
            with torch.no_grad():
                for i in range(0, len(arr), 64):
                    x = torch.tensor(arr[i : i + 64], dtype=torch.long, device=self.device)
                    probs = torch.softmax(self.bilstm_model(x), dim=1).cpu().numpy()
                    out.append(probs)
            return np.vstack(out)

        if model_id == "distilbert":
            if self.distilbert_model is None or self.distilbert_tokenizer is None:
                raise HTTPException(status_code=503, detail="DistilBERT checkpoint not loaded.")
            out = []
            with torch.no_grad():
                for i in range(0, len(cleaned), 32):
                    enc = self.distilbert_tokenizer(
                        cleaned[i : i + 32],
                        truncation=True,
                        padding=True,
                        max_length=192,
                        return_tensors="pt",
                    ).to(self.device)
                    probs = torch.softmax(self.distilbert_model(**enc).logits, dim=1).cpu().numpy()
                    out.append(probs)
            return np.vstack(out)

        raise HTTPException(status_code=404, detail=f"Model '{model_id}' not found.")


registry = ModelRegistry()


@asynccontextmanager
async def lifespan(app: FastAPI):
    registry.load_all()
    print(f"[API] Loaded {len(registry.loaded_models)}/6 models on {registry.device}: {registry.loaded_models}")
    yield


app = FastAPI(
    title="StressLens Research API",
    description="Non-diagnostic stress-related language detection with 6 trained models and LIME/SHAP explanations.",
    version="1.0.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=False,
    allow_methods=["GET", "POST"],
    allow_headers=["*"],
)


def binary_entropy(p: float) -> float:
    p_clip = min(max(p, 1e-7), 1.0 - 1e-7)
    return -(p_clip * math.log2(p_clip) + (1.0 - p_clip) * math.log2(1.0 - p_clip))


def uncertainty_band(entropy: float) -> str:
    if entropy < 0.47:
        return "Low uncertainty"
    if entropy < 0.81:
        return "Moderate uncertainty"
    return "High uncertainty"


def compute_lime(model_id: str, text: str) -> list[AttributionItem]:
    num_samples = 220 if model_id == "distilbert" else 350
    registry.lime_explainer.random_state = np.random.RandomState(42)

    def pred_fn(samples: list[str]) -> np.ndarray:
        return registry.predict_proba_batch(model_id, samples)

    exp = registry.lime_explainer.explain_instance(
        text, pred_fn, num_features=10, num_samples=num_samples, labels=(1,)
    )
    return [AttributionItem(token=str(tok).lower(), weight=round(float(w), 4)) for tok, w in exp.as_list(label=1)]


def compute_shap(model_id: str, text: str) -> list[AttributionItem]:
    max_evals = 120 if model_id == "distilbert" else 180

    def pred_fn(samples) -> np.ndarray:
        if isinstance(samples, np.ndarray):
            samples = samples.tolist()
        return registry.predict_proba_batch(model_id, [str(s) for s in samples])

    masker = shap.maskers.Text(r"\W+")
    explainer = shap.Explainer(pred_fn, masker, output_names=["No Stress", "Stress"])
    sv = explainer([text], max_evals=max_evals)
    vals = sv.values[0, :, 1]
    toks = sv.data[0]
    merged: dict[str, float] = {}
    for tok, val in zip(toks, vals):
        clean_tok = re.sub(r"[^a-zA-Z']", "", str(tok)).lower()
        if not clean_tok:
            continue
        merged[clean_tok] = merged.get(clean_tok, 0.0) + float(val)
    ranked = sorted(merged.items(), key=lambda kv: abs(kv[1]), reverse=True)[:10]
    return [AttributionItem(token=k, weight=round(float(v), 4)) for k, v in ranked]


def read_json_or_404(path: Path) -> dict:
    if not path.exists():
        raise HTTPException(status_code=404, detail=f"Artifact not yet generated: {path.name}")
    return json.loads(path.read_text(encoding="utf-8"))


@app.get("/api/health")
def health():
    return {
        "status": "ok",
        "device": str(registry.device),
        "loaded_models": registry.loaded_models,
        "total_expected": len(MODEL_IDS),
        "privacy_notice": PRIVACY_NOTICE,
    }


@app.get("/api/models")
def list_models():
    return {
        "models": [
            {
                "model_id": mid,
                "display_name": MODEL_DISPLAY_NAMES[mid],
                "family": MODEL_FAMILY[mid],
                "loaded": mid in registry.loaded_models,
            }
            for mid in MODEL_IDS
        ]
    }


@app.post("/api/predict", response_model=PredictionResult)
def predict(req: PredictRequest):
    cleaned = clean_text(req.text, "minimal")
    if len(cleaned) < 3:
        raise HTTPException(status_code=400, detail="Input text contains insufficient content after cleaning.")

    t0 = time.perf_counter()
    probs = registry.predict_proba_batch(req.model_id, [req.text])[0]
    latency_ms = (time.perf_counter() - t0) * 1000.0

    prob_no_stress = float(probs[0])
    prob_stress = float(probs[1])
    pred_label = 1 if prob_stress >= 0.5 else 0
    confidence = max(prob_stress, prob_no_stress)
    ent = binary_entropy(prob_stress)

    lime_items = None
    shap_items = None
    if req.include_explanation and req.explanation_method != "none":
        if len(cleaned.split()) >= 2:
            if req.explanation_method in ("both", "lime"):
                lime_items = compute_lime(req.model_id, cleaned)
            if req.explanation_method in ("both", "shap"):
                shap_items = compute_shap(req.model_id, cleaned)

    return PredictionResult(
        model_id=req.model_id,
        display_name=MODEL_DISPLAY_NAMES[req.model_id],
        family=MODEL_FAMILY[req.model_id],
        predicted_label=pred_label,
        predicted_class=LABEL_NAMES[pred_label],
        probability_stress=round(prob_stress, 4),
        probability_no_stress=round(prob_no_stress, 4),
        confidence=round(confidence, 4),
        uncertainty_entropy=round(ent, 4),
        uncertainty_band=uncertainty_band(ent),
        latency_ms=round(latency_ms, 2),
        preprocessing_applied="minimal (URL/handle/HTML stripping, lowercase)",
        cleaned_preview=cleaned[:280],
        lime_attributions=lime_items,
        shap_attributions=shap_items,
        disclaimer=DISCLAIMER,
        privacy_notice=PRIVACY_NOTICE,
    )


@app.get("/api/results/summary")
def get_results_summary():
    return read_json_or_404(RESULTS_DIR / "evaluation_report.json")


@app.get("/api/results/ablation")
def get_ablation():
    return read_json_or_404(RESULTS_DIR / "preprocessing_ablation.json")


@app.get("/api/results/xai")
def get_xai():
    return read_json_or_404(RESULTS_DIR / "xai_report.json")


@app.get("/api/results/dataset")
def get_dataset_manifest():
    return read_json_or_404(PROCESSED_DATA_DIR / "split_manifest.json")


@app.get("/api/results/training-logs")
def get_training_logs():
    return {
        "traditional": read_json_or_404(RESULTS_DIR / "traditional_training_log.json"),
        "bilstm": read_json_or_404(RESULTS_DIR / "bilstm_training_log.json"),
        "distilbert": read_json_or_404(RESULTS_DIR / "distilbert_training_log.json"),
    }
