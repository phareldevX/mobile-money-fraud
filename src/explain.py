"""SHAP explanations for the tree model: global importance and single alerts."""
from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import shap

from src.config import SEED
from src.features import FEATURE_LABELS


def _french(X: pd.DataFrame) -> pd.DataFrame:
    return X.rename(columns=FEATURE_LABELS)


def compute_shap(model, X: pd.DataFrame, max_rows: int = 5000, must_include=None):
    """SHAP values on a sample of X (TreeExplainer is exact and fast for XGBoost).

    ``must_include``: index labels (e.g. alerts to explain) always kept in the sample.
    """
    if len(X) > max_rows:
        keep = pd.Index(must_include if must_include is not None else [])
        rest = X.drop(index=keep, errors="ignore").sample(
            n=max_rows - len(keep), random_state=SEED
        )
        X = pd.concat([X.loc[keep], rest])
    explainer = shap.TreeExplainer(model)
    explanation = explainer(_french(X))
    return explanation, X


def plot_global_importance(explanation, title: str = "Importance globale des variables (SHAP)"):
    plt.figure(figsize=(8, 5))
    shap.plots.bar(explanation, max_display=12, show=False)
    fig = plt.gcf()
    fig.axes[0].set_title(title)
    fig.axes[0].set_xlabel("Impact moyen |SHAP| sur le score (log-odds)")
    return fig


def plot_beeswarm(explanation, title: str = "Effet des variables sur le risque de fraude (SHAP)"):
    plt.figure(figsize=(8, 5))
    shap.plots.beeswarm(explanation, max_display=12, show=False)
    fig = plt.gcf()
    fig.axes[0].set_title(title)
    fig.axes[0].set_xlabel("Valeur SHAP (← diminue le risque | augmente le risque →)")
    return fig


def plot_alert(explanation, row: int, title: str):
    """Waterfall plot: how each feature pushed one transaction's score."""
    plt.figure(figsize=(8, 5))
    shap.plots.waterfall(explanation[row], max_display=10, show=False)
    fig = plt.gcf()
    fig.axes[0].set_title(title)
    return fig


def describe_alert(explanation, row: int, top: int = 3) -> str:
    """One-sentence plain-French summary of the top drivers of an alert."""
    vals = explanation.values[row]
    names = explanation.feature_names
    data = explanation.data[row]
    order = np.argsort(-np.abs(vals))[:top]
    parts = [
        f"{names[i]} = {data[i]:,.2f} ({'+' if vals[i] > 0 else '−'}{abs(vals[i]):.2f})".replace(",", " ")
        for i in order
    ]
    return "Principaux facteurs : " + " ; ".join(parts)
