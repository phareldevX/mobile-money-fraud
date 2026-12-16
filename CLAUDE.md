# mobile-money-fraud: project conventions

Fraud detection on PaySim mobile money transactions (simulated data). Audience: central-bank
reviewers (economists, statisticians, IT) who value rigour and interpretability over raw scores.

## Data
- Raw file: `data/raw/paysim.csv` (Kaggle `ealaxi/paysim1`, renamed). Never commit `data/`.
- Cached as `data/processed/paysim.parquet` after the first load (see `src/data.py`).
- Always state in README and figure captions that the data is **simulated**.

## Machine constraints
- Windows laptop, 16 GB RAM, CPU only. Optimised dtypes (float32, category).
- No heavy deep learning. If a fit takes > ~10 min, subsample negatives for prototyping.

## Methodology (non-negotiable)
1. Leakage: balance columns (`oldbalance*`, `newbalance*`) are analysed explicitly; every model is
   compared **with and without** them.
2. Temporal split on `step` (first 80 % of rows / last 20 %), never random. Threshold tuning uses a
   temporal validation slice carved from train, never the test set.
3. Imbalance: no accuracy. PR-AUC, precision, recall, F1, confusion matrix. `class_weight` /
   `scale_pos_weight` rather than SMOTE.
4. Models: Isolation Forest vs logistic regression (baseline) vs XGBoost.
5. Decision threshold chosen by business cost (missed fraud vs false alert).
6. SHAP on the best model: global importance + 2-3 explained alerts.
7. Compare against the existing rule `isFlaggedFraud`.

## Conventions
- Python 3.11+, seed 42 everywhere (`src.config.SEED`).
- Code and code comments in English; README, figure titles and notebook markdown in **French**.
- Figures saved as PNG in `reports/figures/`, sober style, PaySim currency units unless converted.
- When showing code blocks, put the file path at the top.
