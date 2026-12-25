"""Experiment 5: Explainable AI (LIME & SHAP) analysis.

Computes:
  - Word/token-level attributions for both LIME and SHAP on correct & incorrect predictions
  - Agreement between LIME and SHAP (Jaccard@K, Spearman rank correlation on shared tokens)
  - Perturbation stability (repeated LIME runs with different seeds)
  - Faithfulness (deletion / comprehensiveness score: probability drop when top-K attributed words are removed)
  - Global top stress / non-stress indicator terms from SHAP + linear coefficients
"""

import json
import re
import sys
import time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import shap
import torch
from lime.lime_text import LimeTextExplainer
from scipy.stats import spearmanr
from transformers import AutoModelForSequenceClassification, AutoTokenizer

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from ml.config import MODELS_DIR, PRIMARY_SEED, RESULTS_DIR


def tokenize_words(text: str) -> list[str]:
    return re.findall(r"[a-zA-Z']+", str(text).lower())


def remove_words(text: str, words_to_remove: set[str]) -> str:
    tokens = str(text).split()
    kept = [t for t in tokens if re.sub(r"[^a-zA-Z']", "", t).lower() not in words_to_remove]
    return " ".join(kept) if kept else " "


def compute_lime_weights(explainer: LimeTextExplainer, text: str, predict_fn, num_features: int = 10, num_samples: int = 400, seed: int = 42) -> list[dict]:
    explainer.random_state = np.random.RandomState(seed)
    exp = explainer.explain_instance(
        text,
        predict_fn,
        num_features=num_features,
        num_samples=num_samples,
        labels=(1,),
    )
    items = exp.as_list(label=1)
    return [{"token": str(tok).lower(), "weight": round(float(w), 5)} for tok, w in items]


def compute_shap_weights_text(predict_fn, text: str, max_evals: int = 250) -> list[dict]:
    masker = shap.maskers.Text(r"\W+")
    explainer = shap.Explainer(predict_fn, masker, output_names=["No Stress", "Stress"])
    sv = explainer([text], max_evals=max_evals)
    vals = sv.values[0, :, 1]
    toks = sv.data[0]

    # Aggregate sub-tokens (strip whitespace/punctuation tokens)
    merged: dict[str, float] = {}
    for tok, val in zip(toks, vals):
        clean_tok = re.sub(r"[^a-zA-Z']", "", str(tok)).lower()
        if not clean_tok:
            continue
        merged[clean_tok] = merged.get(clean_tok, 0.0) + float(val)

    ranked = sorted(merged.items(), key=lambda kv: abs(kv[1]), reverse=True)[:10]
    return [{"token": tok, "weight": round(float(w), 5)} for tok, w in ranked]


def jaccard_at_k(a: list[str], b: list[str], k: int = 5) -> float:
    sa, sb = set(a[:k]), set(b[:k])
    if not sa and not sb:
        return 1.0
    if not sa or not sb:
        return 0.0
    return len(sa & sb) / len(sa | sb)


def spearman_shared(a_items: list[dict], b_items: list[dict]) -> float | None:
    map_a = {d["token"]: d["weight"] for d in a_items}
    map_b = {d["token"]: d["weight"] for d in b_items}
    shared = sorted(set(map_a) & set(map_b))
    if len(shared) < 3:
        return None
    va = [map_a[t] for t in shared]
    vb = [map_b[t] for t in shared]
    corr, _ = spearmanr(va, vb)
    return None if np.isnan(corr) else round(float(corr), 4)


def make_distilbert_predict_fn(device: torch.device):
    save_dir = MODELS_DIR / "distilbert"
    tokenizer = AutoTokenizer.from_pretrained(save_dir, local_files_only=True)
    model = AutoModelForSequenceClassification.from_pretrained(save_dir, local_files_only=True).to(device)
    model.config.use_kernels = False
    if hasattr(model, "set_use_kernels"):
        model.set_use_kernels(False)
    model.eval()

    def predict_proba(texts: list[str]) -> np.ndarray:
        if isinstance(texts, np.ndarray):
            texts = texts.tolist()
        texts = [str(t) if t is not None else "" for t in texts]
        out = []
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
                probs = torch.softmax(logits, dim=1).cpu().numpy()
                out.append(probs)
        return np.vstack(out)

    return predict_proba


def main() -> None:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    pred_df = pd.read_csv(RESULTS_DIR / "test_predictions.csv")

    # Sample balanced set of correct & incorrect predictions (24 samples total for thorough fast XAI audit)
    pred_df["lr_correct"] = pred_df["pred_logistic_regression"] == pred_df["label"]
    pred_df["db_correct"] = pred_df["pred_distilbert"] == pred_df["label"]

    rng = np.random.default_rng(PRIMARY_SEED)
    correct_pos = pred_df[(pred_df["db_correct"]) & (pred_df["label"] == 1)]
    correct_neg = pred_df[(pred_df["db_correct"]) & (pred_df["label"] == 0)]
    incorrect_fp = pred_df[(~pred_df["db_correct"]) & (pred_df["label"] == 0)]
    incorrect_fn = pred_df[(~pred_df["db_correct"]) & (pred_df["label"] == 1)]

    selected_parts = [
        correct_pos.sample(n=min(6, len(correct_pos)), random_state=PRIMARY_SEED),
        correct_neg.sample(n=min(6, len(correct_neg)), random_state=PRIMARY_SEED),
        incorrect_fp.sample(n=min(6, len(incorrect_fp)), random_state=PRIMARY_SEED),
        incorrect_fn.sample(n=min(6, len(incorrect_fn)), random_state=PRIMARY_SEED),
    ]
    sample_df = pd.concat(selected_parts).drop_duplicates(subset=["text_minimal"]).reset_index(drop=True)
    print(f"[xai_analysis] Auditing {len(sample_df)} test instances (correct + incorrect).")

    lime_explainer = LimeTextExplainer(class_names=["No Stress", "Stress"], random_state=PRIMARY_SEED)

    # 1. Analyze Logistic Regression (fast, interpretable baseline)
    lr_pipe = joblib.load(MODELS_DIR / "logistic_regression.joblib")
    lr_predict = lambda texts: lr_pipe.predict_proba([str(t) for t in texts])

    # 2. Analyze DistilBERT (primary deep transformer model)
    db_predict = make_distilbert_predict_fn(device)

    models_to_audit = [
        ("logistic_regression", lr_predict, 500, 200),
        ("distilbert", db_predict, 300, 150),
    ]

    summary_by_model = {}
    sample_explanations = []

    for model_id, pred_fn, lime_samples, shap_evals in models_to_audit:
        print(f"[xai_analysis] Running LIME + SHAP audit for {model_id}...")
        jacc_scores = []
        spear_scores = []
        stability_scores = []
        lime_faith_drops = []
        shap_faith_drops = []
        lime_times, shap_times = [], []

        for idx, row in sample_df.iterrows():
            text = str(row["text_minimal"])
            if len(text.split()) < 6:
                continue
            base_prob = float(pred_fn([text])[0, 1])
            pred_label = int(base_prob >= 0.5)
            true_label = int(row["label"])

            # LIME run 1
            t0 = time.perf_counter()
            lime_w1 = compute_lime_weights(lime_explainer, text, pred_fn, num_features=10, num_samples=lime_samples, seed=42)
            lime_times.append(time.perf_counter() - t0)

            # LIME run 2 (perturbation stability check)
            lime_w2 = compute_lime_weights(lime_explainer, text, pred_fn, num_features=10, num_samples=lime_samples, seed=99)
            stability_scores.append(jaccard_at_k([d["token"] for d in lime_w1], [d["token"] for d in lime_w2], k=5))

            # SHAP
            t0 = time.perf_counter()
            shap_w = compute_shap_weights_text(pred_fn, text, max_evals=shap_evals)
            shap_times.append(time.perf_counter() - t0)

            # Agreement metrics
            jacc_scores.append(jaccard_at_k([d["token"] for d in lime_w1], [d["token"] for d in shap_w], k=5))
            sp = spearman_shared(lime_w1, shap_w)
            if sp is not None:
                spear_scores.append(sp)

            # Faithfulness (Comprehensiveness): remove top-5 words supporting the predicted class
            if pred_label == 1:
                lime_top = {d["token"] for d in sorted(lime_w1, key=lambda x: x["weight"], reverse=True)[:5] if d["weight"] > 0}
                shap_top = {d["token"] for d in sorted(shap_w, key=lambda x: x["weight"], reverse=True)[:5] if d["weight"] > 0}
                lime_drop = base_prob - float(pred_fn([remove_words(text, lime_top)])[0, 1]) if lime_top else 0.0
                shap_drop = base_prob - float(pred_fn([remove_words(text, shap_top)])[0, 1]) if shap_top else 0.0
            else:
                lime_top = {d["token"] for d in sorted(lime_w1, key=lambda x: x["weight"])[:5] if d["weight"] < 0}
                shap_top = {d["token"] for d in sorted(shap_w, key=lambda x: x["weight"])[:5] if d["weight"] < 0}
                lime_drop = (1.0 - base_prob) - (1.0 - float(pred_fn([remove_words(text, lime_top)])[0, 1])) if lime_top else 0.0
                shap_drop = (1.0 - base_prob) - (1.0 - float(pred_fn([remove_words(text, shap_top)])[0, 1])) if shap_top else 0.0

            lime_faith_drops.append(lime_drop)
            shap_faith_drops.append(shap_drop)

            if len(sample_explanations) < 12 and model_id == "distilbert":
                sample_explanations.append({
                    "model_id": model_id,
                    "subreddit": str(row["subreddit"]),
                    "true_label": true_label,
                    "pred_label": pred_label,
                    "prob_stress": round(base_prob, 4),
                    "is_correct": bool(pred_label == true_label),
                    "excerpt": text[:260] + ("..." if len(text) > 260 else ""),
                    "lime": lime_w1[:8],
                    "shap": shap_w[:8],
                    "jaccard_top5": round(jacc_scores[-1], 4),
                    "lime_faithfulness_drop": round(lime_drop, 4),
                    "shap_faithfulness_drop": round(shap_drop, 4),
                })

        summary_by_model[model_id] = {
            "n_audited": len(jacc_scores),
            "lime_vs_shap_jaccard_top5_mean": round(float(np.mean(jacc_scores)), 4),
            "lime_vs_shap_jaccard_top5_std": round(float(np.std(jacc_scores, ddof=1)), 4) if len(jacc_scores) > 1 else 0.0,
            "lime_vs_shap_spearman_mean": round(float(np.mean(spear_scores)), 4) if spear_scores else None,
            "n_spearman_pairs": len(spear_scores),
            "lime_seed_stability_jaccard5_mean": round(float(np.mean(stability_scores)), 4),
            "lime_comprehensiveness_mean": round(float(np.mean(lime_faith_drops)), 4),
            "shap_comprehensiveness_mean": round(float(np.mean(shap_faith_drops)), 4),
            "lime_avg_sec": round(float(np.mean(lime_times)), 3),
            "shap_avg_sec": round(float(np.mean(shap_times)), 3),
        }
        print(f"  -> {model_id}: {summary_by_model[model_id]}")

    # Extract global top TF-IDF + Logistic Regression weighted terms
    vec = lr_pipe.named_steps["tfidf"]
    clf = lr_pipe.named_steps["clf"]
    feat_names = np.array(vec.get_feature_names_out())
    coefs = clf.coef_[0]
    top_stress_idx = np.argsort(coefs)[-20:][::-1]
    top_nonstress_idx = np.argsort(coefs)[:20]

    global_features = {
        "top_stress_terms": [{"term": str(feat_names[i]), "coef": round(float(coefs[i]), 4)} for i in top_stress_idx],
        "top_no_stress_terms": [{"term": str(feat_names[i]), "coef": round(float(coefs[i]), 4)} for i in top_nonstress_idx],
    }

    report = {
        "summary_by_model": summary_by_model,
        "global_linear_features": global_features,
        "sample_explanations": sample_explanations,
    }

    out_path = RESULTS_DIR / "xai_report.json"
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)
    print(f"[xai_analysis] Saved XAI report to {out_path}")


if __name__ == "__main__":
    main()
