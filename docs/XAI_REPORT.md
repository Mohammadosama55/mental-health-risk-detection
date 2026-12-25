# Explainable AI (LIME & SHAP) Report

Source artifact: `artifacts/results/xai_report.json`.

## Quantitative Audit (`n = 24` balanced correct & misclassified instances)
| Model | Jaccard@5 (LIME↔SHAP) | Spearman $\rho$ | LIME Seed Stability | LIME Comp. Drop | SHAP Comp. Drop | Avg Time (LIME / SHAP) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| Logistic Regression | `0.2831 ± 0.1375` | `0.4958` (`n=24`) | `0.6716` | `0.2617` | `0.1751` | `0.036s / 0.051s` |
| DistilBERT | `0.2874 ± 0.1853` | `0.5031` (`n=19`) | `0.5116` | `0.6004` | `0.3733` | `2.458s / 0.625s` |

## Key Observations
1. **Modest top-5 set agreement:** LIME and SHAP share roughly 28–29% of their top-5 attributed words on average, underscoring the risk of relying on a single local explainer.
2. **Moderate rank correlation:** Across overlapping tokens, Spearman correlation is ~0.50 for both models.
3. **Stronger faithfulness drop for LIME on DistilBERT:** Removing LIME's top-5 positively supporting tokens caused an average probability drop of `0.6004` (vs. `0.3733` for SHAP).
4. **Global linear cues:** First-person singular pronouns (`me`, `my`, `myself`) and distress terms (`feel`, `anxiety`, `scared`, `hate`) strongly favor **Stress**, while second/third-person pronouns (`you`, `we`, `she`) and positive/affiliative words (`great`, `helped`, `thank`) favor **No Stress**.
5. **Non-diagnostic caution:** Attribution weights reflect local model sensitivity on Reddit text, not clinical causality or a person's mental health state.
