# Training and Evaluation Report

Source artifacts: `artifacts/results/traditional_training_log.json`, `bilstm_training_log.json`, `distilbert_training_log.json`, `evaluation_report.json`, and `preprocessing_ablation.json`.

## 1. Multi-Seed Validation Summary
- **Random Forest (`seed=42, 123, 2026`):** `0.7692`, `0.7676`, `0.7529`
- **BiLSTM (`seed=42, 123, 2026`):** `0.7405 ± 0.0208` (seed 42 best epoch 2: `0.7602`; seed 123: `0.7187`; seed 2026: `0.7426`)
- **DistilBERT (`seed=42, 123, 2026`):** `0.8317 ± 0.0088` (seed 42 best epoch 3: `0.8235`; seed 123: `0.8410`; seed 2026: `0.8305`)

## 2. Untouched Test Set Results (`n = 712`)
| Model | Accuracy | Precision | Recall | Macro-F1 (95% CI) | ROC-AUC | PR-AUC | Train (s) | Latency (ms) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| DistilBERT | 0.8048 | 0.7767 | 0.8719 | 0.8030 `[0.7712, 0.8323]` | 0.8808 | 0.8868 | 128.393 | 8.606 |
| Logistic Regression | 0.7317 | 0.7211 | 0.7820 | 0.7302 `[0.6966, 0.7617]` | 0.8267 | 0.8445 | 0.456 | 1.153 |
| Calibrated Linear SVM | 0.7289 | 0.7242 | 0.7657 | 0.7279 `[0.6942, 0.7596]` | 0.8263 | 0.8442 | 0.449 | 3.973 |
| Multinomial NB | 0.7191 | 0.6920 | 0.8202 | 0.7145 `[0.6802, 0.7486]` | 0.8243 | 0.8414 | 0.378 | 0.601 |
| Random Forest | 0.7065 | 0.6820 | 0.8065 | 0.7018 `[0.6667, 0.7349]` | 0.7971 | 0.8065 | 1.245 | 39.439 |
| BiLSTM | 0.6952 | 0.6744 | 0.7902 | 0.6908 `[0.6567, 0.7219]` | 0.7794 | 0.7775 | 9.237 | 2.460 |

## 3. Generated Figures
Saved in `artifacts/results/figures/`:
- `fig1_model_comparison.png`
- `fig2_confusion_matrices.png`
- `fig3_efficiency_tradeoff.png`
- `fig4_preprocessing_ablation.png`
- `fig5_subreddit_errors.png`
- `fig6_global_features.png`
