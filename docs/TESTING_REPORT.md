# Testing Documentation

## 1. Automated Backend & ML API Tests (`pytest tests/test_api.py -v`)
Executed against FastAPI `TestClient` with all 6 real trained checkpoints loaded:

| Test Case | Purpose | Result |
| :--- | :--- | :---: |
| `test_health_and_models` | Verifies `/api/health` returns `ok` and all 6 model IDs in `/api/models` | **PASSED** |
| `test_predict_all_six_models` | Runs genuine inference on all 6 models, checks probability normalization, disclaimers, and zero-retention notice | **PASSED** |
| `test_predict_with_lime_and_shap` | Verifies live LIME and SHAP word attributions are generated and non-empty | **PASSED** |
| `test_input_validation` | Ensures short text (`<5` chars) and invalid `model_id` return HTTP 422 | **PASSED** |
| `test_results_endpoints` | Verifies all 5 research artifact endpoints return HTTP 200 | **PASSED** |

Summary: **`5 passed in 21.28s`**.

## 2. Frontend Build Verification (`npm run build`)
Command: `tsc -b && vite build` in `frontend/`.
Result: **Succeeded cleanly** (`2001 modules transformed`, `dist/` produced with zero TypeScript errors).
