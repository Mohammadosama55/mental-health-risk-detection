"""Central configuration for reproducible experiments, paths, and hyperparameters."""

from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT_DIR / "data"
RAW_DATA_DIR = DATA_DIR / "raw"
PROCESSED_DATA_DIR = DATA_DIR / "processed"
ARTIFACTS_DIR = ROOT_DIR / "artifacts"
MODELS_DIR = ARTIFACTS_DIR / "models"
RESULTS_DIR = ARTIFACTS_DIR / "results"
FIGURES_DIR = RESULTS_DIR / "figures"

for d in (RAW_DATA_DIR, PROCESSED_DATA_DIR, MODELS_DIR, RESULTS_DIR, FIGURES_DIR):
    d.mkdir(parents=True, exist_ok=True)

# Reproducibility
PRIMARY_SEED = 42
SEEDS = [42, 123, 2026]

# Task definition (non-diagnostic: stress-related language detection)
LABEL_NAMES = {0: "No Stress", 1: "Stress"}
TASK_DESCRIPTION = (
    "Binary classification of social media text segments for stress-related "
    "language patterns (non-diagnostic research task)."
)

# Dataset source
HF_DATASET_CANDIDATES = [
    "andreagasparini/dreaddit",
    "asmaab/dreaddit",
]

# Split proportions (applied to grouped, deduplicated train pool; official test kept untouched if clean)
VAL_SIZE = 0.15

# Model identifiers (exactly 6 primary models)
MODEL_IDS = [
    "logistic_regression",
    "svm",
    "multinomial_nb",
    "random_forest",
    "bilstm",
    "distilbert",
]

MODEL_DISPLAY_NAMES = {
    "logistic_regression": "Logistic Regression",
    "svm": "Support Vector Machine",
    "multinomial_nb": "Multinomial Naive Bayes",
    "random_forest": "Random Forest",
    "bilstm": "BiLSTM",
    "distilbert": "DistilBERT",
}

MODEL_FAMILY = {
    "logistic_regression": "Traditional ML",
    "svm": "Traditional ML",
    "multinomial_nb": "Traditional ML",
    "random_forest": "Traditional ML",
    "bilstm": "Deep Learning",
    "distilbert": "Deep Learning (Transformer)",
}

# TF-IDF default config
TFIDF_CONFIG = {
    "max_features": 15000,
    "ngram_range": (1, 2),
    "min_df": 2,
    "max_df": 0.95,
    "sublinear_tf": True,
}

# BiLSTM config
BILSTM_CONFIG = {
    "max_vocab": 20000,
    "max_len": 160,
    "embed_dim": 128,
    "hidden_dim": 128,
    "num_layers": 2,
    "dropout": 0.35,
    "batch_size": 32,
    "epochs": 12,
    "lr": 1.5e-3,
    "weight_decay": 1e-4,
    "patience": 4,
}

# DistilBERT config (tuned for 4GB VRAM RTX 2050)
DISTILBERT_CONFIG = {
    "model_name": "distilbert-base-uncased",
    "max_len": 160,
    "batch_size": 16,
    "eval_batch_size": 32,
    "epochs": 3,
    "lr": 2e-5,
    "weight_decay": 0.01,
    "warmup_ratio": 0.1,
}
