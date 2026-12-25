"""Unified evaluation of all 6 models on the untouched test partition.

Computes:
  - Accuracy, Precision, Recall, Macro-F1, Weighted-F1, ROC-AUC, PR-AUC
  - Confusion matrix
  - Bootstrap 95% confidence intervals (1000 resamples)
  - McNemar's test comparing pairs of models (e.g., DistilBERT vs each baseline)
  - Single-sample & batch inference latency (ms)
  - Error analysis (false positives, false negatives, subreddit breakdown)
"""

import json
import sys
import time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import torch
from scipy.stats import binomtest
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from transformers import AutoModelForSequenceClassification, AutoTokenizer

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from ml.config import (
    MODEL_DISPLAY_NAMES,
    MODEL_FAMILY,
    MODEL_IDS,
    MODELS_DIR,
    PRIMARY_SEED,
    PROCESSED_DATA_DIR,
    RESULTS_DIR,
)
from ml.train_bilstm import BiLSTMClassifier, tokenize_simple


def compute_metrics(y_true: np.ndarray, y_pred: np.ndarray, y_prob: np.ndarray) -> dict:
    cm = confusion_matrix(y_true, y_pred, labels=[0, 1])
    return {
        "accuracy": round(float(accuracy_score(y_true, y_pred)), 4),
        "precision": round(float(precision_score(y_true, y_pred, zero_division=0)), 4),
        "recall": round(float(recall_score(y_true, y_pred, zero_division=0)), 4),
        "macro_f1": round(float(f1_score(y_true, y_pred, average="macro", zero_division=0)), 4),
        "weighted_f1": round(float(f1_score(y_true, y_pred, average="weighted", zero_division=0)), 4),
        "roc_auc": round(float(roc_auc_score(y_true, y_prob)), 4),
        "pr_auc": round(float(average_precision_score(y_true, y_prob)), 4),
        "confusion_matrix": cm.tolist(),  # [[TN, FP], [FN, TP]]
    }


def bootstrap_ci(y_true: np.ndarray, y_pred: np.ndarray, y_prob: np.ndarray, n_boot: int = 1000, seed: int = PRIMARY_SEED) -> dict:
    rng = np.random.default_rng(seed)
    n = len(y_true)
    accs, f1s, aucs = [], [], []
    for _ in range(n_boot):
        idx = rng.integers(0, n, size=n)
        yt = y_true[idx]
        yp = y_pred[idx]
        ypr = y_prob[idx]
        if len(np.unique(yt)) < 2:
            continue
        accs.append(accuracy_score(yt, yp))
        f1s.append(f1_score(yt, yp, average="macro"))
        aucs.append(roc_auc_score(yt, ypr))
    return {
        "accuracy_ci95": [round(float(np.percentile(accs, 2.5)), 4), round(float(np.percentile(accs, 97.5)), 4)],
        "macro_f1_ci95": [round(float(np.percentile(f1s, 2.5)), 4), round(float(np.percentile(f1s, 97.5)), 4)],
        "roc_auc_ci95": [round(float(np.percentile(aucs, 2.5)), 4), round(float(np.percentile(aucs, 97.5)), 4)],
    }


def mcnemar_exact(y_true: np.ndarray, pred_a: np.ndarray, pred_b: np.ndarray) -> dict:
    correct_a = pred_a == y_true
    correct_b = pred_b == y_true
    b = int(np.sum(correct_a & ~correct_b))  # A right, B wrong
    c = int(np.sum(~correct_a & correct_b))  # A wrong, B right
    n_disc = b + c
    if n_disc == 0:
        return {"b_only_a": 0, "c_only_b": 0, "p_value": 1.0, "significant_0_05": False}
    res = binomtest(min(b, c), n_disc, 0.5, alternative="two-sided")
    return {
        "b_only_a": b,
        "c_only_b": c,
        "p_value": round(float(res.pvalue), 6),
        "significant_0_05": bool(res.pvalue < 0.05),
    }


def predict_traditional(model_id: str, texts: list[str]) -> tuple[np.ndarray, np.ndarray, float, float]:
    pipe = joblib.load(MODELS_DIR / f"{model_id}.joblib")
    t0 = time.perf_counter()
    probs = pipe.predict_proba(texts)[:, 1]
    batch_ms = (time.perf_counter() - t0) * 1000.0
    preds = (probs >= 0.5).astype(int)

    # Single-sample latency (median over 30 samples)
    single_times = []
    for t in texts[:30]:
        s0 = time.perf_counter()
        _ = pipe.predict_proba([t])
        single_times.append((time.perf_counter() - s0) * 1000.0)
    return preds, probs, round(float(np.median(single_times)), 3), round(float(batch_ms / len(texts)), 4)


def predict_bilstm(texts: list[str], device: torch.device) -> tuple[np.ndarray, np.ndarray, float, float]:
    ckpt = torch.load(MODELS_DIR / "bilstm" / "bilstm_best.pt", map_location=device, weights_only=False)
    cfg = ckpt["config"]
    word2idx = ckpt["vocab_word2idx"]
    model = BiLSTMClassifier(
        vocab_size=ckpt["vocab_size"],
        embed_dim=cfg["embed_dim"],
        hidden_dim=cfg["hidden_dim"],
        num_layers=cfg["num_layers"],
        dropout=cfg["dropout"],
    ).to(device)
    model.load_state_dict(ckpt["state_dict"])
    model.eval()

    max_len = cfg["max_len"]

    def encode_batch(batch_texts: list[str]) -> torch.Tensor:
        arr = []
        for t in batch_texts:
            ids = [word2idx.get(tok, 1) for tok in tokenize_simple(t)[:max_len]]
            if len(ids) < max_len:
                ids.extend([0] * (max_len - len(ids)))
            arr.append(ids)
        return torch.tensor(arr, dtype=torch.long, device=device)

    all_probs = []
    t0 = time.perf_counter()
    with torch.no_grad():
        for i in range(0, len(texts), 64):
            x = encode_batch(texts[i : i + 64])
            logits = model(x)
            p = torch.softmax(logits, dim=1)[:, 1].cpu().numpy()
            all_probs.append(p)
    batch_ms = (time.perf_counter() - t0) * 1000.0
    probs = np.concatenate(all_probs)
    preds = (probs >= 0.5).astype(int)

    single_times = []
    with torch.no_grad():
        for t in texts[:30]:
            s0 = time.perf_counter()
            x = encode_batch([t])
            _ = torch.softmax(model(x), dim=1)
            if device.type == "cuda":
                torch.cuda.synchronize()
            single_times.append((time.perf_counter() - s0) * 1000.0)

    return preds, probs, round(float(np.median(single_times)), 3), round(float(batch_ms / len(texts)), 4)


def predict_distilbert(texts: list[str], device: torch.device) -> tuple[np.ndarray, np.ndarray, float, float]:
    save_dir = MODELS_DIR / "distilbert"
    tokenizer = AutoTokenizer.from_pretrained(save_dir, local_files_only=True)
    model = AutoModelForSequenceClassification.from_pretrained(save_dir, local_files_only=True).to(device)
    model.config.use_kernels = False
    if hasattr(model, "set_use_kernels"):
        model.set_use_kernels(False)
    model.eval()

    all_probs = []
    t0 = time.perf_counter()
    with torch.no_grad():
        for i in range(0, len(texts), 32):
            enc = tokenizer(
                texts[i : i + 32],
                truncation=True,
                padding=True,
                max_length=192,
                return_tensors="pt",
            ).to(device)
            logits = model(**enc).logits
            p = torch.softmax(logits, dim=1)[:, 1].cpu().numpy()
            all_probs.append(p)
    if device.type == "cuda":
        torch.cuda.synchronize()
    batch_ms = (time.perf_counter() - t0) * 1000.0
    probs = np.concatenate(all_probs)
    preds = (probs >= 0.5).astype(int)

    single_times = []
    with torch.no_grad():
        for t in texts[:30]:
            s0 = time.perf_counter()
            enc = tokenizer([t], truncation=True, padding=True, max_length=192, return_tensors="pt").to(device)
            _ = torch.softmax(model(**enc).logits, dim=1)
            if device.type == "cuda":
                torch.cuda.synchronize()
            single_times.append((time.perf_counter() - s0) * 1000.0)

    del model
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    return preds, probs, round(float(np.median(single_times)), 3), round(float(batch_ms / len(texts)), 4)


def main() -> None:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    test_df = pd.read_csv(PROCESSED_DATA_DIR / "test.csv")
    texts = test_df["text_minimal"].fillna("").tolist()
    y_true = test_df["label"].astype(int).to_numpy()

    # Load training logs for train_sec and model_size_mb
    trad_log = json.loads((RESULTS_DIR / "traditional_training_log.json").read_text(encoding="utf-8"))
    bilstm_log = json.loads((RESULTS_DIR / "bilstm_training_log.json").read_text(encoding="utf-8"))
    distil_log = json.loads((RESULTS_DIR / "distilbert_training_log.json").read_text(encoding="utf-8"))

    all_preds = {}
    all_probs = {}
    evaluation_rows = []

    for model_id in MODEL_IDS:
        print(f"[evaluate_all] Evaluating {model_id}...")
        if model_id in trad_log:
            preds, probs, single_ms, per_sample_batch_ms = predict_traditional(model_id, texts)
            train_sec = trad_log[model_id]["best_config_train_sec"]
            size_mb = trad_log[model_id]["model_size_mb"]
        elif model_id == "bilstm":
            preds, probs, single_ms, per_sample_batch_ms = predict_bilstm(texts, device)
            train_sec = bilstm_log["primary_train_sec"]
            size_mb = bilstm_log["model_size_mb"]
        else:
            preds, probs, single_ms, per_sample_batch_ms = predict_distilbert(texts, device)
            train_sec = distil_log["primary_train_sec"]
            size_mb = distil_log["model_size_mb"]

        all_preds[model_id] = preds
        all_probs[model_id] = probs
        metrics = compute_metrics(y_true, preds, probs)
        ci = bootstrap_ci(y_true, preds, probs)

        row = {
            "model_id": model_id,
            "display_name": MODEL_DISPLAY_NAMES[model_id],
            "family": MODEL_FAMILY[model_id],
            **metrics,
            **ci,
            "train_time_sec": train_sec,
            "single_inference_ms": single_ms,
            "batch_per_sample_ms": per_sample_batch_ms,
            "model_size_mb": size_mb,
        }
        evaluation_rows.append(row)
        print(f"  -> Acc={row['accuracy']}, Macro-F1={row['macro_f1']} {row['macro_f1_ci95']}, ROC-AUC={row['roc_auc']}, Latency={single_ms}ms")

    # Save per-sample predictions
    pred_df = test_df[["post_id", "subreddit", "text_raw", "text_minimal", "label", "word_len"]].copy()
    for model_id in MODEL_IDS:
        pred_df[f"pred_{model_id}"] = all_preds[model_id]
        pred_df[f"prob_{model_id}"] = np.round(all_probs[model_id], 4)
    pred_df.to_csv(RESULTS_DIR / "test_predictions.csv", index=False)

    # McNemar comparisons: DistilBERT vs every other model + BiLSTM vs Logistic Regression
    mcnemar_results = {}
    for other_id in MODEL_IDS:
        if other_id != "distilbert":
            mcnemar_results[f"distilbert_vs_{other_id}"] = mcnemar_exact(
                y_true, all_preds["distilbert"], all_preds[other_id]
            )
    mcnemar_results["bilstm_vs_logistic_regression"] = mcnemar_exact(
        y_true, all_preds["bilstm"], all_preds["logistic_regression"]
    )

    # Experiment 2: Traditional ML vs Deep Learning group comparison
    trad_rows = [r for r in evaluation_rows if r["family"] == "Traditional ML"]
    dl_rows = [r for r in evaluation_rows if r["family"].startswith("Deep Learning")]
    trad_vs_dl = {
        "traditional_ml": {
            "count": len(trad_rows),
            "mean_accuracy": round(float(np.mean([r["accuracy"] for r in trad_rows])), 4),
            "mean_macro_f1": round(float(np.mean([r["macro_f1"] for r in trad_rows])), 4),
            "mean_roc_auc": round(float(np.mean([r["roc_auc"] for r in trad_rows])), 4),
            "best_model": max(trad_rows, key=lambda r: r["macro_f1"])["display_name"],
            "best_macro_f1": max(trad_rows, key=lambda r: r["macro_f1"])["macro_f1"],
        },
        "deep_learning": {
            "count": len(dl_rows),
            "mean_accuracy": round(float(np.mean([r["accuracy"] for r in dl_rows])), 4),
            "mean_macro_f1": round(float(np.mean([r["macro_f1"] for r in dl_rows])), 4),
            "mean_roc_auc": round(float(np.mean([r["roc_auc"] for r in dl_rows])), 4),
            "best_model": max(dl_rows, key=lambda r: r["macro_f1"])["display_name"],
            "best_macro_f1": max(dl_rows, key=lambda r: r["macro_f1"])["macro_f1"],
        },
    }

    # Experiment 4: Error analysis on best model (DistilBERT) + comparison with Logistic Regression
    best_id = max(evaluation_rows, key=lambda r: r["macro_f1"])["model_id"]
    err_df = pred_df.copy()
    err_df["best_correct"] = err_df[f"pred_{best_id}"] == err_df["label"]
    err_df["error_type"] = np.where(
        err_df["best_correct"],
        "correct",
        np.where(err_df["label"] == 1, "false_negative", "false_positive"),
    )

    sub_err = []
    for sub, grp in err_df.groupby("subreddit"):
        sub_err.append({
            "subreddit": str(sub),
            "n_samples": int(len(grp)),
            "accuracy": round(float(grp["best_correct"].mean()), 4),
            "macro_f1": round(float(f1_score(grp["label"], grp[f"pred_{best_id}"], average="macro", zero_division=0)), 4),
            "false_positives": int((grp["error_type"] == "false_positive").sum()),
            "false_negatives": int((grp["error_type"] == "false_negative").sum()),
        })

    # Length bucket analysis
    err_df["len_bucket"] = pd.cut(err_df["word_len"], bins=[0, 50, 100, 150, 1000], labels=["<=50", "51-100", "101-150", ">150"])
    len_err = []
    for bucket, grp in err_df.groupby("len_bucket", observed=False):
        if len(grp) == 0:
            continue
        len_err.append({
            "word_len_bucket": str(bucket),
            "n_samples": int(len(grp)),
            "accuracy": round(float(grp["best_correct"].mean()), 4),
        })

    # Representative misclassified examples (anonymized/truncated excerpt only for research error analysis)
    fps = err_df[err_df["error_type"] == "false_positive"].sort_values(f"prob_{best_id}", ascending=False).head(5)
    fns = err_df[err_df["error_type"] == "false_negative"].sort_values(f"prob_{best_id}", ascending=True).head(5)

    def pack_examples(df_sub):
        return [
            {
                "subreddit": str(r["subreddit"]),
                "word_len": int(r["word_len"]),
                "true_label": int(r["label"]),
                "pred_prob": float(r[f"prob_{best_id}"]),
                "excerpt": str(r["text_minimal"])[:180] + ("..." if len(str(r["text_minimal"])) > 180 else ""),
            }
            for _, r in df_sub.iterrows()
        ]

    # Unanimous failure count across all 6 models
    any_correct = np.zeros(len(pred_df), dtype=bool)
    for m_id in MODEL_IDS:
        any_correct |= (pred_df[f"pred_{m_id}"].to_numpy() == y_true)
    all_wrong_count = int((~any_correct).sum())

    error_analysis = {
        "analyzed_model": best_id,
        "total_test_samples": int(len(err_df)),
        "total_errors": int((~err_df["best_correct"]).sum()),
        "false_positives": int((err_df["error_type"] == "false_positive").sum()),
        "false_negatives": int((err_df["error_type"] == "false_negative").sum()),
        "unanimous_errors_across_all_6_models": all_wrong_count,
        "subreddit_breakdown": sorted(sub_err, key=lambda x: x["accuracy"]),
        "length_bucket_breakdown": len_err,
        "high_confidence_false_positives": pack_examples(fps),
        "high_confidence_false_negatives": pack_examples(fns),
    }

    full_report = {
        "test_samples": int(len(test_df)),
        "models": evaluation_rows,
        "trad_vs_dl": trad_vs_dl,
        "mcnemar_tests": mcnemar_results,
        "error_analysis": error_analysis,
    }

    with open(RESULTS_DIR / "evaluation_report.json", "w", encoding="utf-8") as f:
        json.dump(full_report, f, indent=2)

    pd.DataFrame(evaluation_rows).to_csv(RESULTS_DIR / "evaluation_summary.csv", index=False)
    print(f"[evaluate_all] Saved complete evaluation report to {RESULTS_DIR / 'evaluation_report.json'}")


if __name__ == "__main__":
    main()
