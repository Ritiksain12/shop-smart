# Shop Smart: Purchase Intent Prediction

Predicts whether an e-commerce browsing session will end in a purchase, so a shop can target high-intent visitors (chat prompts, offers, retargeting) instead of everyone.

**Live demo:** https://shop-smart-zyqemtyny3beewtak27kv4.streamlit.app/

## Project structure
```
shop_smart_complete.ipynb   # full analysis: cleaning, EDA, modelling, tuning, explainability
shop_smart_ecommerce.csv    # dataset (12,330 sessions, 17 features, target = Revenue)
app/
  app.py                    # Streamlit app
  shop_smart_model.joblib   # trained pipeline + decision threshold
  requirements.txt
```

## Approach
1. Removed 125 duplicate sessions; fixed dtypes (boolean `Weekend`, ID-coded `Region`/`Browser`/etc. treated as categorical)
2. EDA: class balance (15.6% purchases), seasonality, visitor type, correlations
3. Leakage-free scikit-learn `Pipeline` (scaling + one-hot encoding inside the pipeline), stratified split
4. 5-fold stratified CV comparison: Decision Tree, Logistic Regression, Random Forest, XGBoost
5. `RandomizedSearchCV` on XGBoost, scored on PR-AUC
6. One-time evaluation on the held-out test set; decision threshold tuned on out-of-fold training predictions
7. Explainability with permutation importance and SHAP

## Results (held-out test set)
| Metric | Value |
|---|---|
| ROC-AUC | 0.936 |
| PR-AUC | 0.753 |
| F1 (threshold 0.5) | 0.67 |
| F1 (tuned threshold) | 0.69 |

Key drivers: `PageValues` (dominant), month (November converts best), `ExitRates`, `BounceRates`, visitor type.

> Replace these numbers with the ones from your own run of the notebook.

## Run locally
```bash
pip install -r app/requirements.txt
streamlit run app/app.py
```
To retrain, run all cells of `shop_smart_complete.ipynb` (needs `seaborn` and `matplotlib` as well); it regenerates `shop_smart_model.joblib`.

## Limitations
Single dataset, no time-based split, probabilities are not calibrated, and category codes are anonymised.
