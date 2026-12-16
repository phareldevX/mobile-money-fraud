"""Model factories and a common scoring interface.

Three families are compared:
* Isolation Forest: unsupervised, never sees labels (anomaly score).
* Logistic regression: interpretable supervised baseline.
* XGBoost: gradient-boosted trees, the expected best performer.

Imbalance is handled with class weights (``class_weight`` / ``scale_pos_weight``)
rather than oversampling such as SMOTE, which invents synthetic frauds.
"""
from __future__ import annotations

import time

import numpy as np
from sklearn.ensemble import IsolationForest
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import FunctionTransformer, StandardScaler
from xgboost import XGBClassifier

from src.config import SEED


def signed_log1p(x):
    """log1p that keeps the sign: tames heavy-tailed amounts and balances."""
    x = np.asarray(x, dtype="float64")
    return np.sign(x) * np.log1p(np.abs(x))


def make_logreg() -> object:
    return make_pipeline(
        FunctionTransformer(signed_log1p, feature_names_out="one-to-one"),
        StandardScaler(),
        LogisticRegression(class_weight="balanced", max_iter=2000, random_state=SEED),
    )


def make_xgb(y_train: np.ndarray | None = None, **overrides) -> XGBClassifier:
    """XGBoost tuned for CPU. scale_pos_weight = n_neg / n_pos re-weights frauds."""
    spw = 1.0
    if y_train is not None:
        n_pos = int(np.sum(y_train))
        spw = (len(y_train) - n_pos) / max(n_pos, 1)
    params = dict(
        n_estimators=400,
        max_depth=6,
        learning_rate=0.05,
        subsample=0.8,
        colsample_bytree=0.8,
        min_child_weight=5,
        tree_method="hist",
        eval_metric="aucpr",
        scale_pos_weight=spw,
        n_jobs=-1,
        random_state=SEED,
    )
    params.update(overrides)
    return XGBClassifier(**params)


def make_iforest(contamination: float | str = "auto") -> IsolationForest:
    return IsolationForest(
        n_estimators=200,
        max_samples=256,
        contamination=contamination,
        n_jobs=-1,
        random_state=SEED,
    )


def fit(model, X, y=None, verbose: bool = True):
    """Fit and report wall-clock time (useful to respect the 10-minute budget)."""
    start = time.perf_counter()
    if isinstance(model, IsolationForest):
        model.fit(X)  # unsupervised: labels are deliberately ignored
    else:
        model.fit(X, y)
    if verbose:
        print(f"{type(model).__name__ if not hasattr(model, 'steps') else model.steps[-1][0]}"
              f" entraîné en {time.perf_counter() - start:.1f} s")
    return model


def predict_scores(model, X) -> np.ndarray:
    """Higher score = more suspicious, for every model family."""
    if isinstance(model, IsolationForest):
        return -model.score_samples(X)
    return model.predict_proba(X)[:, 1]
