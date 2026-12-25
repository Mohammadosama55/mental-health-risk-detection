# Software Requirements Specification (SRS)

## 1. Purpose
StressLens is a research web platform and reproducible ML experimentation suite for binary stress-related language detection with explainable AI (LIME & SHAP).

## 2. Functional Requirements
- **FR-1:** Preprocess social media text deterministically (`raw`, `minimal`, `full` modes).
- **FR-2:** Load and serve all six trained models (`logistic_regression`, `svm`, `multinomial_nb`, `random_forest`, `bilstm`, `distilbert`) via REST API.
- **FR-3:** Return predicted class (`No Stress` / `Stress`), calibrated probability, binary entropy uncertainty score, uncertainty band, and inference latency.
- **FR-4:** Compute live LIME and SHAP word-level attributions on demand for any submitted text.
- **FR-5:** Expose verified evaluation metrics, confusion matrices, McNemar tests, preprocessing ablation, error analysis, dataset manifest, and XAI audit reports.
- **FR-6:** Provide a responsive 7-page React frontend (Home, AI Text Analysis, Model Comparison, Explainable AI, Methodology, Research Findings, About & Ethics).

## 3. Non-Functional Requirements
- **NFR-1 (Privacy):** Zero-retention processing; submitted text is never written to disk, database, or logs.
- **NFR-2 (Safety):** Every prediction includes a non-diagnostic research disclaimer.
- **NFR-3 (Validation):** Strict Pydantic request validation (`min_length=5`, `max_length=4000`, allowed `model_id` enum).
- **NFR-4 (Reproducibility):** Fixed random seeds (`42`, `123`, `2026`), pinned split manifest with SHA-256 checksums, JSON/CSV artifact exports.
- **NFR-5 (Usability):** Responsive layout across desktop and mobile viewports.
