"""Metrics for imbalanced data, cost-based threshold and plotting helpers.

Accuracy is never reported: with ~0.1 % fraud, flagging nothing scores 99.9 %.

Cost model (kept deliberately simple so it can be explained to non-specialists):
* a missed fraud (false negative) costs its amount: the money is lost;
* a false alert (false positive) costs a fixed amount ``fp_cost``: an analyst
  review plus friction for an honest customer whose payment is blocked.
The chosen threshold minimises the total cost on a validation period.
"""
from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import (
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
)

from src.config import DATA_CAPTION, FIGURES_DIR


# --------------------------------------------------------------------------- metrics
def summarize(y_true, scores, threshold: float, name: str = "") -> dict:
    """PR-AUC (threshold-free) plus metrics at the chosen threshold."""
    y_true = np.asarray(y_true)
    y_pred = (np.asarray(scores) >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    return {
        "modèle": name,
        "PR-AUC": average_precision_score(y_true, scores),
        "précision": precision_score(y_true, y_pred, zero_division=0),
        "rappel": recall_score(y_true, y_pred, zero_division=0),
        "F1": f1_score(y_true, y_pred, zero_division=0),
        "alertes": int(tp + fp),
        "VP": int(tp),
        "FP": int(fp),
        "FN": int(fn),
        "VN": int(tn),
        "seuil": float(threshold),
    }


def cost_table(y_true, scores, fn_cost, fp_cost: float) -> pd.DataFrame:
    """Total cost for every possible threshold, computed in one sorted pass.

    ``fn_cost`` is a scalar or a per-row array (e.g. the transaction amount).
    Flagging rule: alert if score >= threshold.
    """
    y = np.asarray(y_true).astype(bool)
    s = np.asarray(scores, dtype="float64")
    fn_w = np.broadcast_to(np.asarray(fn_cost, dtype="float64"), s.shape) * y
    order = np.argsort(-s, kind="stable")
    s, y, fn_w = s[order], y[order], fn_w[order]

    caught_value = np.cumsum(fn_w)          # fraud value stopped by the top-k alerts
    tp = np.cumsum(y)
    fp = np.cumsum(~y)
    # A threshold can only sit at the end of a group of tied scores.
    last_of_tie = np.r_[s[1:] != s[:-1], True]
    idx = np.flatnonzero(last_of_tie)

    total_fraud_value = fn_w.sum()
    n_pos = y.sum()
    table = pd.DataFrame(
        {
            "seuil": s[idx],
            "alertes": idx + 1,
            "VP": tp[idx],
            "FP": fp[idx],
            "coût_fraudes_manquées": total_fraud_value - caught_value[idx],
            "coût_fausses_alertes": fp[idx] * fp_cost,
        }
    )
    # Option "flag nothing" (threshold above every score).
    table = pd.concat(
        [
            pd.DataFrame({"seuil": [np.inf], "alertes": [0], "VP": [0], "FP": [0],
                          "coût_fraudes_manquées": [total_fraud_value],
                          "coût_fausses_alertes": [0.0]}),
            table,
        ],
        ignore_index=True,
    )
    table["coût_total"] = table["coût_fraudes_manquées"] + table["coût_fausses_alertes"]
    table["rappel"] = table["VP"] / max(n_pos, 1)
    table["précision"] = table["VP"] / table["alertes"].clip(lower=1)
    return table


def best_threshold_by_cost(y_true, scores, fn_cost, fp_cost: float) -> tuple[float, pd.DataFrame]:
    table = cost_table(y_true, scores, fn_cost, fp_cost)
    best = table.loc[table["coût_total"].idxmin()]
    return float(best["seuil"]), table


def threshold_for_max_f1(y_true, scores) -> float:
    prec, rec, thr = precision_recall_curve(y_true, scores)
    f1 = 2 * prec * rec / np.clip(prec + rec, 1e-12, None)
    return float(thr[np.argmax(f1[:-1])])


# --------------------------------------------------------------------------- plots
def _caption(fig) -> None:
    # Placed below the axes; bbox_inches="tight" in save_fig keeps it in the PNG.
    fig.text(0.99, -0.03, DATA_CAPTION, ha="right", va="top", fontsize=7, color="grey")


def save_fig(fig, name: str, figures_dir: Path | str = FIGURES_DIR) -> Path:
    figures_dir = Path(figures_dir)
    figures_dir.mkdir(parents=True, exist_ok=True)
    _caption(fig)
    path = figures_dir / f"{name}.png"
    fig.savefig(path, dpi=150, bbox_inches="tight")
    return path


def plot_pr_curves(curves: dict[str, tuple], base_rate: float, title: str):
    """``curves`` maps a label to (y_true, scores)."""
    fig, ax = plt.subplots(figsize=(7, 5))
    for label, (y, s) in curves.items():
        prec, rec, _ = precision_recall_curve(y, s)
        ap = average_precision_score(y, s)
        ax.plot(rec, prec, lw=1.8, label=f"{label} (PR-AUC = {ap:.3f})")
    ax.axhline(base_rate, ls="--", color="grey", lw=1, label=f"Aléatoire ({base_rate:.4f})")
    ax.set(xlabel="Rappel (part des fraudes détectées)",
           ylabel="Précision (part des alertes justifiées)",
           title=title, xlim=(0, 1), ylim=(0, 1.02))
    ax.legend(loc="lower left", fontsize=8)
    ax.grid(alpha=0.3)
    return fig


def plot_confusion(y_true, scores, threshold: float, title: str):
    y_pred = (np.asarray(scores) >= threshold).astype(int)
    cm = confusion_matrix(y_true, y_pred, labels=[0, 1])
    fig, ax = plt.subplots(figsize=(4.8, 4))
    ax.imshow(cm, cmap="Blues", norm=plt.matplotlib.colors.LogNorm(vmin=1, vmax=max(cm.max(), 2)))
    labels = [["Vrais négatifs", "Fausses alertes"], ["Fraudes manquées", "Fraudes détectées"]]
    for i in range(2):
        for j in range(2):
            ax.text(j, i, f"{labels[i][j]}\n{cm[i, j]:,}".replace(",", " "),
                    ha="center", va="center", fontsize=9,
                    color="white" if cm[i, j] > cm.max() / 10 else "black")
    ax.set_xticks([0, 1], ["Prédit : légitime", "Prédit : fraude"])
    ax.set_yticks([0, 1], ["Réel : légitime", "Réel : fraude"])
    ax.set_title(title)
    return fig


def plot_cost_curve(table: pd.DataFrame, best_threshold: float, title: str, unit: str = "unités PaySim"):
    t = table[np.isfinite(table["seuil"])]
    fig, ax = plt.subplots(figsize=(7, 4.5))
    ax.plot(t["seuil"], t["coût_total"], label="Coût total", lw=2)
    ax.plot(t["seuil"], t["coût_fraudes_manquées"], label="Fraudes manquées", lw=1, ls="--")
    ax.plot(t["seuil"], t["coût_fausses_alertes"], label="Fausses alertes", lw=1, ls=":")
    ax.axvline(best_threshold, color="red", lw=1, label=f"Seuil retenu = {best_threshold:.3f}")
    ax.set(xlabel="Seuil de décision (score du modèle)", ylabel=f"Coût ({unit})", title=title)
    ax.set_yscale("log")
    ax.set_ylim(bottom=max(t["coût_total"].min() / 20, 1))
    ax.legend(fontsize=8)
    ax.grid(alpha=0.3)
    return fig


def results_table(rows: list[dict]) -> pd.DataFrame:
    df = pd.DataFrame(rows).set_index("modèle")
    return df.round({"PR-AUC": 3, "précision": 3, "rappel": 3, "F1": 3, "seuil": 4})
