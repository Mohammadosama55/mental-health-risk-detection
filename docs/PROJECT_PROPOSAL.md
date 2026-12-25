# Capstone Project Proposal

## Title
**Deep Learning-Based Mental Health Risk Detection from Social Media Text Using Transformer Models and Explainable AI (StressLens)**

## Background & Problem Statement
Online social media platforms contain rich linguistic expressions of everyday stress, distress, and coping. Automated text classification systems can support non-diagnostic academic research into stress-related language patterns, yet two methodological gaps frequently undermine existing studies:
1. **Unfair or leaky evaluation protocols** where duplicate text segments or multiple segments from the same post span training and test sets.
2. **Unverified post-hoc explanations** where LIME or SHAP attributions are presented without cross-method consistency, stability, or faithfulness auditing.

## Objectives
1. Construct a deduplicated, `post_id`-grouped, leakage-resistant benchmark split from Dreaddit.
2. Independently implement and tune **six models**: Logistic Regression, Calibrated Linear SVM, Multinomial Naive Bayes, Random Forest, BiLSTM (attention + max pooling), and fine-tuned DistilBERT.
3. Conduct six comparative experiments: overall performance with bootstrap 95% CIs and McNemar's test, Traditional ML vs. Deep Learning comparison, preprocessing ablation, error analysis, LIME vs. SHAP explainability auditing, and efficiency vs. accuracy trade-offs.
4. Deliver a privacy-first, zero-retention full-stack web application (FastAPI + React/TypeScript/Tailwind).
5. Author an original IEEE-style research paper grounded strictly in executed experimental results and 2024–2026 literature.

## Non-Diagnostic Scope
This project detects **stress-related language patterns** for academic research and education only. It does **not** diagnose mental illness or provide clinical assessments.
