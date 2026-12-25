"""Generate publication-ready figures strictly from executed experimental JSON outputs."""

import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from ml.config import FIGURES_DIR, RESULTS_DIR

sns.set_theme(style="whitegrid", context="paper", font_scale=1.15)
PALETTE = ["#3b82f6", "#6366f1", "#0ea5e9", "#64748b", "#f59e0b", "#10b981"]


def main() -> None:
    eval_report = json.loads((RESULTS_DIR / "evaluation_report.json").read_text(encoding="utf-8"))
    models = eval_report["models"]
    names = [m["display_name"] for m in models]

    # Figure 1: Model Performance Comparison with 95% bootstrap CIs (Macro-F1, Accuracy, ROC-AUC)
    fig, ax = plt.subplots(figsize=(10.5, 5.2))
    x = np.arange(len(models))
    w = 0.25

    acc = [m["accuracy"] for m in models]
    f1 = [m["macro_f1"] for m in models]
    auc = [m["roc_auc"] for m in models]

    f1_err = [
        [m["macro_f1"] - m["macro_f1_ci95"][0] for m in models],
        [m["macro_f1_ci95"][1] - m["macro_f1"] for m in models],
    ]

    b1 = ax.bar(x - w, acc, width=w, label="Accuracy", color="#3b82f6", edgecolor="white")
    b2 = ax.bar(x, f1, width=w, label="Macro-F1 (95% CI)", color="#10b981", edgecolor="white", yerr=f1_err, capsize=3)
    b3 = ax.bar(x + w, auc, width=w, label="ROC-AUC", color="#6366f1", edgecolor="white")

    ax.set_ylabel("Score")
    ax.set_title("Six-Model Test Performance Comparison (Leakage-Resistant Dreaddit Split)")
    ax.set_xticks(x)
    ax.set_xticklabels(names, rotation=15, ha="right")
    ax.set_ylim(0.5, 0.95)
    ax.legend(frameon=True, loc="upper left")
    for bars in (b1, b2, b3):
        for bar in bars:
            h = bar.get_height()
            ax.annotate(f"{h:.3f}", xy=(bar.get_x() + bar.get_width() / 2, h), xytext=(0, 3), textcoords="offset points", ha="center", va="bottom", fontsize=7.5)
    plt.tight_layout()
    fig.savefig(FIGURES_DIR / "fig1_model_comparison.png", dpi=220)
    plt.close(fig)

    # Figure 2: Confusion matrices grid (2x3)
    fig, axes = plt.subplots(2, 3, figsize=(12.5, 7.2))
    for ax, m in zip(axes.flat, models):
        cm = np.array(m["confusion_matrix"])
        sns.heatmap(
            cm,
            annot=True,
            fmt="d",
            cmap="Blues",
            cbar=False,
            xticklabels=["No Stress", "Stress"],
            yticklabels=["No Stress", "Stress"],
            ax=ax,
        )
        ax.set_title(f"{m['display_name']}\n(Macro-F1: {m['macro_f1']:.3f})")
        ax.set_xlabel("Predicted")
        ax.set_ylabel("Actual")
    plt.suptitle("Test Set Confusion Matrices Across All Six Models", fontsize=14, y=1.01)
    plt.tight_layout()
    fig.savefig(FIGURES_DIR / "fig2_confusion_matrices.png", dpi=220, bbox_inches="tight")
    plt.close(fig)

    # Figure 3: Efficiency vs Macro-F1 trade-off (latency & model size)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.5, 4.6))
    for m, col in zip(models, PALETTE):
        ax1.scatter(m["single_inference_ms"], m["macro_f1"], s=140, color=col, edgecolor="black", linewidth=0.6)
        ax1.annotate(m["display_name"], (m["single_inference_ms"], m["macro_f1"]), xytext=(6, 4), textcoords="offset points", fontsize=8.5)
        ax2.scatter(m["train_time_sec"], m["macro_f1"], s=140, color=col, edgecolor="black", linewidth=0.6)
        ax2.annotate(m["display_name"], (m["train_time_sec"], m["macro_f1"]), xytext=(6, 4), textcoords="offset points", fontsize=8.5)
    ax1.set_xscale("log")
    ax1.set_xlabel("Single-Sample Inference Latency (ms, log scale)")
    ax1.set_ylabel("Test Macro-F1")
    ax1.set_title("Accuracy vs. Inference Latency")
    ax2.set_xscale("log")
    ax2.set_xlabel("Training Time (s, log scale)")
    ax2.set_ylabel("Test Macro-F1")
    ax2.set_title("Accuracy vs. Training Time")
    plt.tight_layout()
    fig.savefig(FIGURES_DIR / "fig3_efficiency_tradeoff.png", dpi=220)
    plt.close(fig)

    # Figure 4: Preprocessing Ablation Study
    abl_path = RESULTS_DIR / "preprocessing_ablation.json"
    if abl_path.exists():
        abl_df = pd.DataFrame(json.loads(abl_path.read_text(encoding="utf-8"))["ablation_results"])
        fig, ax = plt.subplots(figsize=(8.5, 4.6))
        sns.barplot(data=abl_df, x="model_id", y="test_macro_f1", hue="preprocessing_mode", palette="viridis", ax=ax)
        ax.set_title("Experiment 3: Preprocessing Ablation Study (Test Macro-F1)")
        ax.set_xlabel("Model")
        ax.set_ylabel("Test Macro-F1")
        ax.set_ylim(0.6, 0.85)
        plt.tight_layout()
        fig.savefig(FIGURES_DIR / "fig4_preprocessing_ablation.png", dpi=220)
        plt.close(fig)

    # Figure 5: Subreddit Error Analysis
    sub_df = pd.DataFrame(eval_report["error_analysis"]["subreddit_breakdown"])
    fig, ax = plt.subplots(figsize=(9.5, 4.8))
    sns.barplot(data=sub_df, y="subreddit", x="accuracy", color="#0ea5e9", ax=ax)
    ax.set_title(f"Error Analysis: Accuracy by Subreddit ({eval_report['error_analysis']['analyzed_model']})")
    ax.set_xlabel("Test Accuracy")
    ax.set_ylabel("Subreddit")
    ax.set_xlim(0.4, 1.0)
    for i, (_, r) in enumerate(sub_df.iterrows()):
        ax.text(r["accuracy"] + 0.008, i, f"{r['accuracy']:.3f} (n={r['n_samples']})", va="center", fontsize=8.5)
    plt.tight_layout()
    fig.savefig(FIGURES_DIR / "fig5_subreddit_errors.png", dpi=220)
    plt.close(fig)

    # Figure 6: Explainable AI (LIME vs SHAP summary + Global top features)
    xai_path = RESULTS_DIR / "xai_report.json"
    if xai_path.exists():
        xai = json.loads(xai_path.read_text(encoding="utf-8"))
        top_s = xai["global_linear_features"]["top_stress_terms"][:12][::-1]
        top_n = xai["global_linear_features"]["top_no_stress_terms"][:12]
        combined = top_n + top_s
        terms = [c["term"] for c in combined]
        vals = [c["coef"] for c in combined]
        colors = ["#3b82f6" if v < 0 else "#ef4444" for v in vals]

        fig, ax = plt.subplots(figsize=(9.2, 6.2))
        ax.barh(terms, vals, color=colors)
        ax.axvline(0, color="black", linewidth=0.8)
        ax.set_title("Top Global TF-IDF Logistic Regression Features\n(Negative = No Stress, Positive = Stress)")
        ax.set_xlabel("Model Coefficient")
        plt.tight_layout()
        fig.savefig(FIGURES_DIR / "fig6_global_features.png", dpi=220)
        plt.close(fig)

    print(f"[generate_figures] Generated figures in {FIGURES_DIR}")


if __name__ == "__main__":
    main()
