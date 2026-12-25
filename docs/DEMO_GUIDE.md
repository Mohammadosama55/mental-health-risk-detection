# Live Capstone Demonstration Guide

1. **Introduction (1 min):** Open **Home** page. Emphasize the non-diagnostic research scope (detecting *stress-related language patterns*, not diagnosing mental illness) and the leakage-resistant Dreaddit split KPIs.
2. **Dataset & Methodology (2 min):** Open **Methodology**. Show the exact zero-leakage split manifest (`train=2,403`, `val=416`, `test=712`, 3 cross-split text overlaps removed) and the 6 model architectures.
3. **Live Inference & Explainability (3 min):** Open **AI Text Analysis**. Click *Load: Work Stress Example*, select **DistilBERT**, choose **LIME + SHAP**, and click **Analyze Text**. Walk through the Stress score, Shannon entropy uncertainty band, latency, and side-by-side LIME/SHAP word attributions. Repeat with *Everyday Update Example* or a traditional model (`Logistic Regression`) to show speed vs. nuance.
4. **Model Comparison & Significance (2 min):** Open **Model Comparison**. Show the bar chart, 95% bootstrap CIs, confusion matrices, efficiency scatter plot, and McNemar exact paired tests.
5. **XAI Audit & Research Findings (2 min):** Open **Explainable AI** and **Research Findings**. Highlight LIME vs. SHAP Jaccard@5, seed stability, comprehensiveness drop, preprocessing ablation, and subreddit error breakdown.
6. **Ethics & Limitations (1 min):** Open **About & Ethics**. Review zero-retention privacy, domain shift limitations, prohibited uses, and 2024–2026 citations.
