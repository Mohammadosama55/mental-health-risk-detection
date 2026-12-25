"""Experiment 3: Preprocessing ablation study across raw, minimal, and full cleaning."""

import json
import sys
from pathlib import Path

import pandas as pd
from sklearn.calibration import CalibratedClassifierCV
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import Pipeline
from sklearn.svm import LinearSVC

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from ml.config import PRIMARY_SEED, PROCESSED_DATA_DIR, RESULTS_DIR, TFIDF_CONFIG
from ml.preprocessing import clean_text


def main() -> None:
    train_df = pd.read_csv(PROCESSED_DATA_DIR / "train.csv")
    val_df = pd.read_csv(PROCESSED_DATA_DIR / "val.csv")
    test_df = pd.read_csv(PROCESSED_DATA_DIR / "test.csv")

    # Load best params from traditional_training_log if available
    trad_log_path = RESULTS_DIR / "traditional_training_log.json"
    trad_log = json.loads(trad_log_path.read_text(encoding="utf-8")) if trad_log_path.exists() else {}
    lr_c = trad_log.get("logistic_regression", {}).get("best_params", {}).get("C", 1.0)
    svm_c = trad_log.get("svm", {}).get("best_params", {}).get("C", 0.5)
    nb_a = trad_log.get("multinomial_nb", {}).get("best_params", {}).get("alpha", 0.5)

    modes = ["raw", "minimal", "full"]
    models = {
        "logistic_regression": lambda: LogisticRegression(C=lr_c, max_iter=2000, random_state=PRIMARY_SEED),
        "svm": lambda: CalibratedClassifierCV(LinearSVC(C=svm_c, random_state=PRIMARY_SEED, max_iter=3000), cv=5),
        "multinomial_nb": lambda: MultinomialNB(alpha=nb_a),
    }

    y_tr = train_df["label"].astype(int).to_numpy()
    y_val = val_df["label"].astype(int).to_numpy()
    y_te = test_df["label"].astype(int).to_numpy()

    rows = []
    for mode in modes:
        X_tr = train_df["text_raw"].fillna("").apply(lambda t: clean_text(t, mode)).tolist()
        X_val = val_df["text_raw"].fillna("").apply(lambda t: clean_text(t, mode)).tolist()
        X_te = test_df["text_raw"].fillna("").apply(lambda t: clean_text(t, mode)).tolist()

        for model_id, clf_fn in models.items():
            pipe = Pipeline([
                ("tfidf", TfidfVectorizer(**TFIDF_CONFIG)),
                ("clf", clf_fn()),
            ])
            pipe.fit(X_tr, y_tr)
            val_f1 = f1_score(y_val, pipe.predict(X_val), average="macro")
            te_pred = pipe.predict(X_te)
            te_prob = pipe.predict_proba(X_te)[:, 1]
            rows.append({
                "preprocessing_mode": mode,
                "model_id": model_id,
                "val_macro_f1": round(float(val_f1), 4),
                "test_accuracy": round(float(accuracy_score(y_te, te_pred)), 4),
                "test_macro_f1": round(float(f1_score(y_te, te_pred, average="macro")), 4),
                "test_roc_auc": round(float(roc_auc_score(y_te, te_prob)), 4),
            })

    out = {"ablation_results": rows}
    with open(RESULTS_DIR / "preprocessing_ablation.json", "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2)
    pd.DataFrame(rows).to_csv(RESULTS_DIR / "preprocessing_ablation.csv", index=False)
    print(f"[ablation_preprocessing] Completed {len(rows)} ablation runs.")


if __name__ == "__main__":
    main()
