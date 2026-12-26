# Shop Smart: Purchase Intent Prediction

Predicts whether an e-commerce browsing session will end in a purchase, so a shop can target high-intent visitors (chat prompts, offers, retargeting) instead of everyone.

**Live demo:** https://shop-smart-zyqemtyny3beewtak27kv4.streamlit.app/

## Data

- 12,330 e-commerce sessions; 125 duplicate sessions removed, leaving 12,205 sessions.
- 17 session features (pages viewed and time on administrative, informational and product pages, bounce/exit rates, page value, special-day closeness, month, visitor type, weekend, and anonymised operating-system, browser, region and traffic-type codes).
- Target: `Revenue` — whether the session ended in a purchase. 15.6% of sessions converted, so the data is imbalanced and accuracy would be a misleading metric.

## Approach

1. Removed 125 duplicate sessions and fixed dtypes (boolean `Weekend`; ID-coded `Region`, `Browser`, `OperatingSystems` and `TrafficType` treated as categorical).
2. EDA on class balance, seasonality, visitor type and correlations.
3. Leakage-free scikit-learn `Pipeline` (scaling and one-hot encoding fitted inside the pipeline), with a stratified train/test split.
4. Compared Decision Tree, Logistic Regression, Random Forest and XGBoost with 5-fold stratified cross-validation.
5. Tuned XGBoost with `RandomizedSearchCV`, scored on PR-AUC.
6. Evaluated once on the held-out test set; the decision threshold was tuned on out-of-fold training predictions to maximise F1, rather than defaulting to 0.5.
7. Explained predictions with permutation importance and SHAP; the Streamlit app shows the top SHAP drivers for each session scored.

## Results (held-out test set)

| Metric | Value |
|---|---|
| ROC-AUC | 0.936 |
| PR-AUC | 0.753 |
| F1 (threshold 0.5) | 0.67 |
| F1 (tuned threshold) | 0.69 |

Key drivers: `PageValues` (dominant), month (November converts best), `ExitRates`, `BounceRates` and visitor type.

## Tech stack

Python, scikit-learn, XGBoost, SHAP, Pandas, Streamlit, joblib

## Repository structure

```
app.py                    # Streamlit app: purchase probability + SHAP drivers
shop_smart_model.joblib   # trained pipeline + decision threshold
requirements.txt          # dependencies
```

## Run locally

```bash
pip install -r requirements.txt
streamlit run app.py
```

## Limitations and next steps

- Single historical dataset with no time-based split, so live traffic may drift from the training distribution.
- Probabilities are not calibrated.
- Category codes (browser, region, etc.) are anonymised, which limits how actionable some drivers are.
- Next: add the training notebook and dataset (or a link to its source) to this repository so every result above is reproducible from the repo, and add probability calibration.

## Author

Ritik Sain — [LinkedIn](https://www.linkedin.com/in/ritikrj23) · [GitHub](https://github.com/Ritiksain12)
