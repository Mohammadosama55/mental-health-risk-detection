# API Documentation (StressLens FastAPI)

Base URL (local): `http://127.0.0.1:8000`
Interactive OpenAPI docs: `http://127.0.0.1:8000/docs`

## Endpoints

### `GET /api/health`
Returns API status, compute device (`cuda`/`cpu`), loaded models, and zero-retention privacy notice.

### `GET /api/models`
Lists all 6 registered models (`logistic_regression`, `svm`, `multinomial_nb`, `random_forest`, `bilstm`, `distilbert`), family, and load status.

### `POST /api/predict`
Runs real model inference and optional live LIME/SHAP explanations in memory (zero text retention).

**Request Body**
```json
{
  "text": "I feel overwhelmed with deadlines and cannot sleep properly.",
  "model_id": "distilbert",
  "include_explanation": true,
  "explanation_method": "both"
}
```
Validation: `text` length 5–4000 characters; `model_id` must be one of the 6 registered models; `explanation_method` in `["both", "lime", "shap", "none"]`.

**Response Body**
Returns `predicted_label`, `predicted_class`, `probability_stress`, `probability_no_stress`, `confidence`, `uncertainty_entropy`, `uncertainty_band`, `latency_ms`, `lime_attributions`, `shap_attributions`, `disclaimer`, and `privacy_notice`.

### `GET /api/results/summary`
Returns `artifacts/results/evaluation_report.json` (6-model metrics, CIs, McNemar tests, error analysis).

### `GET /api/results/ablation`
Returns `artifacts/results/preprocessing_ablation.json`.

### `GET /api/results/xai`
Returns `artifacts/results/xai_report.json` (LIME vs SHAP agreement, stability, faithfulness, global features).

### `GET /api/results/dataset`
Returns `data/processed/split_manifest.json` (leakage audit, split stats, SHA-256 checksums).

### `GET /api/results/training-logs`
Returns tuning logs, multi-seed validation scores, and epoch loss histories.
