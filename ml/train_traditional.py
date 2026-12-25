"""Train Traditional ML Models 1-4: Logistic Regression, SVM, MultinomialNB, Random Forest.

All hyperparameters are selected on the validation split (never the test split).
Stochastic models (Random Forest) are evaluated across multiple seeds.
"""

import json
import sys
import time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.calibration import CalibratedClassifierCV
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import Pipeline
from sklearn.svm import LinearSVC

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from ml.config import (
    MODELS_DIR,
    PRIMARY_SEED,
    PROCESSED_DATA_DIR,
    RESULTS_DIR,
    SEEDS,
    TFIDF_CONFIG,
)


def make_tfidf() -> TfidfVectorizer:
    return TfidfVectorizer(**TFIDF_CONFIG)


def train_logistic_regression(X_tr, y_tr, X_val, y_val):
    best_c, best_f1, best_pipe = None, -1.0, None
    tuning_log = []
    for c in [0.25, 0.5, 1.0, 2.0, 4.0]:
        t0 = time.perf_counter()
        pipe = Pipeline([
            ("tfidf", make_tfidf()),
            ("clf", LogisticRegression(C=c, max_iter=2000, random_state=PRIMARY_SEED, solver="lbfgs")),
        ])
        pipe.fit(X_tr, y_tr)
        val_pred = pipe.predict(X_val)
        val_f1 = float(f1_score(y_val, val_pred, average="macro"))
        elapsed = time.perf_counter() - t0
        tuning_log.append({"C": c, "val_macro_f1": round(val_f1, 4), "train_sec": round(elapsed, 3)})
        if val_f1 > best_f1:
            best_f1, best_c, best_pipe = val_f1, c, pipe
    return best_pipe, {"best_params": {"C": best_c}, "val_macro_f1": round(best_f1, 4), "tuning_log": tuning_log}


def train_svm(X_tr, y_tr, X_val, y_val):
    best_c, best_f1, best_pipe = None, -1.0, None
    tuning_log = []
    for c in [0.1, 0.25, 0.5, 1.0, 2.0]:
        t0 = time.perf_counter()
        base_svc = LinearSVC(C=c, random_state=PRIMARY_SEED, max_iter=3000)
        clf = CalibratedClassifierCV(base_svc, cv=5, method="sigmoid")
        pipe = Pipeline([
            ("tfidf", make_tfidf()),
            ("clf", clf),
        ])
        pipe.fit(X_tr, y_tr)
        val_pred = pipe.predict(X_val)
        val_f1 = float(f1_score(y_val, val_pred, average="macro"))
        elapsed = time.perf_counter() - t0
        tuning_log.append({"C": c, "val_macro_f1": round(val_f1, 4), "train_sec": round(elapsed, 3)})
        if val_f1 > best_f1:
            best_f1, best_c, best_pipe = val_f1, c, pipe
    return best_pipe, {"best_params": {"C": best_c}, "val_macro_f1": round(best_f1, 4), "tuning_log": tuning_log}


def train_multinomial_nb(X_tr, y_tr, X_val, y_val):
    best_a, best_f1, best_pipe = None, -1.0, None
    tuning_log = []
    for alpha in [0.1, 0.25, 0.5, 1.0, 2.0]:
        t0 = time.perf_counter()
        pipe = Pipeline([
            ("tfidf", make_tfidf()),
            ("clf", MultinomialNB(alpha=alpha)),
        ])
        pipe.fit(X_tr, y_tr)
        val_pred = pipe.predict(X_val)
        val_f1 = float(f1_score(y_val, val_pred, average="macro"))
        elapsed = time.perf_counter() - t0
        tuning_log.append({"alpha": alpha, "val_macro_f1": round(val_f1, 4), "train_sec": round(elapsed, 3)})
        if val_f1 > best_f1:
            best_f1, best_a, best_pipe = val_f1, alpha, pipe
    return best_pipe, {"best_params": {"alpha": best_a}, "val_macro_f1": round(best_f1, 4), "tuning_log": tuning_log}


def train_random_forest(X_tr, y_tr, X_val, y_val):
    best_params, best_f1 = None, -1.0
    tuning_log = []
    for max_depth in [16, 32, None]:
        for min_samples_leaf in [1, 2]:
            t0 = time.perf_counter()
            pipe = Pipeline([
                ("tfidf", make_tfidf()),
                ("clf", RandomForestClassifier(
                    n_estimators=300,
                    max_depth=max_depth,
                    min_samples_leaf=min_samples_leaf,
                    random_state=PRIMARY_SEED,
                    n_jobs=-1,
                )),
            ])
            pipe.fit(X_tr, y_tr)
            val_pred = pipe.predict(X_val)
            val_f1 = float(f1_score(y_val, val_pred, average="macro"))
            elapsed = time.perf_counter() - t0
            tuning_log.append({
                "n_estimators": 300,
                "max_depth": max_depth,
                "min_samples_leaf": min_samples_leaf,
                "val_macro_f1": round(val_f1, 4),
                "train_sec": round(elapsed, 3),
            })
            if val_f1 > best_f1:
                best_f1 = val_f1
                best_params = {"n_estimators": 300, "max_depth": max_depth, "min_samples_leaf": min_samples_leaf}

    # Multi-seed run with best hyperparameters
    seed_results = []
    primary_pipe = None
    for seed in SEEDS:
        t0 = time.perf_counter()
        pipe = Pipeline([
            ("tfidf", make_tfidf()),
            ("clf", RandomForestClassifier(**best_params, random_state=seed, n_jobs=-1)),
        ])
        pipe.fit(X_tr, y_tr)
        val_pred = pipe.predict(X_val)
        val_f1 = float(f1_score(y_val, val_pred, average="macro"))
        elapsed = time.perf_counter() - t0
        seed_results.append({"seed": seed, "val_macro_f1": round(val_f1, 4), "train_sec": round(elapsed, 3)})
        if seed == PRIMARY_SEED:
            primary_pipe = pipe

    return primary_pipe, {
        "best_params": best_params,
        "val_macro_f1": round(best_f1, 4),
        "tuning_log": tuning_log,
        "seed_results": seed_results,
    }


def main() -> None:
    train_df = pd.read_csv(PROCESSED_DATA_DIR / "train.csv")
    val_df = pd.read_csv(PROCESSED_DATA_DIR / "val.csv")

    X_tr = train_df["text_minimal"].fillna("").tolist()
    y_tr = train_df["label"].astype(int).to_numpy()
    X_val = val_df["text_minimal"].fillna("").tolist()
    y_val = val_df["label"].astype(int).to_numpy()

    trainers = {
        "logistic_regression": train_logistic_regression,
        "svm": train_svm,
        "multinomial_nb": train_multinomial_nb,
        "random_forest": train_random_forest,
    }

    summary = {}
    for model_id, fn in trainers.items():
        print(f"[train_traditional] Training {model_id}...")
        t_start = time.perf_counter()
        pipe, info = fn(X_tr, y_tr, X_val, y_val)
        total_sec = time.perf_counter() - t_start

        # Measure single-model refit time with best params for fair efficiency reporting
        model_path = MODELS_DIR / f"{model_id}.joblib"
        joblib.dump(pipe, model_path)

        # Pick best-param train_sec from tuning_log
        best_train_sec = next(
            (r["train_sec"] for r in info["tuning_log"] if all(r.get(k) == v for k, v in info["best_params"].items())),
            total_sec,
        )
        info["best_config_train_sec"] = round(float(best_train_sec), 3)
        info["total_tuning_sec"] = round(float(total_sec), 3)
        info["model_size_mb"] = round(model_path.stat().st_size / (1024 * 1024), 3)
        info["tfidf_config"] = TFIDF_CONFIG
        info["preprocessing"] = "minimal"
        summary[model_id] = info
        print(f"  -> best_params={info['best_params']}, val_macro_f1={info['val_macro_f1']}, train_sec={info['best_config_train_sec']}s, size={info['model_size_mb']}MB")

    out_path = RESULTS_DIR / "traditional_training_log.json"
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    print(f"[train_traditional] Saved log to {out_path}")


if __name__ == "__main__":
    main()
