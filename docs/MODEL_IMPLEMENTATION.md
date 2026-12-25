# Model Implementation Documentation

All six models are independently implemented in `ml/` and served directly by `backend/main.py` using identical `minimal` preprocessing (`ml/preprocessing.py`).

| # | Model | Implementation | Artifact Path | Key Hyperparameters | Size (MB) |
| :-: | :--- | :--- | :--- | :--- | ---: |
| 1 | Logistic Regression | `ml/train_traditional.py` | `artifacts/models/logistic_regression.joblib` | TF-IDF (15k, 1–2 n-gram), `C=4.0`, `lbfgs` | 0.665 |
| 2 | Calibrated Linear SVM | `ml/train_traditional.py` | `artifacts/models/svm.joblib` | TF-IDF (15k, 1–2 n-gram), `LinearSVC(C=0.5)` + 5-fold sigmoid calibration | 1.126 |
| 3 | Multinomial Naive Bayes | `ml/train_traditional.py` | `artifacts/models/multinomial_nb.joblib` | TF-IDF (15k, 1–2 n-gram), `alpha=0.1` | 1.009 |
| 4 | Random Forest | `ml/train_traditional.py` | `artifacts/models/random_forest.joblib` | TF-IDF (15k, 1–2 n-gram), `n_estimators=300`, `max_depth=None`, `min_samples_leaf=2` | 55.296 |
| 5 | BiLSTM | `ml/train_bilstm.py` | `artifacts/models/bilstm/bilstm_best.pt` | 2-layer BiLSTM (`embed=128`, `hidden=128`, `dropout=0.35`, attn+max pool, AdamW `1.5e-3`) | 12.216 |
| 6 | DistilBERT | `ml/train_distilbert.py` | `artifacts/models/distilbert/` | `distilbert-base-uncased`, `max_len=160`, `lr=2e-5`, `batch=16`, `epochs=3`, FP16 CUDA | 256.105 |
