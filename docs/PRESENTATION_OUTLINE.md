# Capstone Presentation Slide Outline (12 Slides)

1. **Title Slide:** StressLens — Deep Learning-Based Stress-Related Language Detection Using Transformer Models & Explainable AI.
2. **Motivation & Non-Diagnostic Scope:** Why stress-related language analysis matters; explicit distinction from clinical diagnosis.
3. **Literature Review (2024–2026) & Research Gaps:** Recent progress (StressRoBERTa 2026, MentalGLM 2025, RED 2025, XAI survey 2024); gaps in leakage-free evaluation and XAI faithfulness auditing.
4. **Research Questions:** Six concrete experimental RQs covering model comparison, ML vs. DL, preprocessing ablation, error analysis, XAI consistency, and efficiency.
5. **Dataset & Leakage-Resistant Splitting:** Dreaddit provenance, duplicate removal (19 train duplicates), 3 cross-split text overlaps removed, `GroupShuffleSplit(group=post_id)`.
6. **System Architecture:** End-to-end ML pipeline → FastAPI zero-retention backend → 7-page React/TS/Tailwind app.
7. **Six Implemented Models:** LogReg, Calibrated Linear SVM, MultinomialNB, Random Forest, BiLSTM (attention+max pool), fine-tuned DistilBERT (FP16).
8. **Experiment 1 & 2 — Performance Results:** Verified metrics table, 95% bootstrap CIs, confusion matrices, McNemar exact tests *(populate directly from `evaluation_report.json`)*.
9. **Experiment 3 & 4 — Ablation & Error Analysis:** `raw` vs `minimal` vs `full` cleaning; subreddit & length-bucket accuracy breakdown; unanimous errors.
10. **Experiment 5 — Explainable AI Audit:** LIME vs SHAP Jaccard@5, Spearman, seed stability, comprehensiveness drop, global indicators, and live UI demo.
11. **Experiment 6 — Efficiency Trade-Off & Ethics:** Accuracy vs. latency/training time/model size; zero-retention privacy, domain shift limitations, prohibited uses.
12. **Conclusions & Future Work:** Summary of evidence-backed findings, limitations, and next steps (cross-platform validation, calibrated multi-class severity).
