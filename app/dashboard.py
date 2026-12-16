"""Streamlit dashboard: explore the alert threshold on the test period.

Runs on a small exported sample (app/data/test_sample.parquet, produced by
notebooks/02_modelisation.ipynb), so it can be deployed without the 470 MB CSV.
Run locally:  streamlit run app/dashboard.py
"""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st

DATA_DIR = Path(__file__).parent / "data"

st.set_page_config(page_title="Fraude mobile money – PaySim", layout="wide")


@st.cache_data
def load():
    df = pd.read_parquet(DATA_DIR / "test_sample.parquet")
    meta = json.loads((DATA_DIR / "meta.json").read_text())
    # Legit rows were subsampled for the export: weight them back to full-test counts.
    df["weight"] = np.where(df["isFraud"] == 1, 1.0, 1.0 / meta["legit_sampling_ratio"])
    return df, meta


def evaluate(df: pd.DataFrame, thr: float, fp_cost: float) -> dict:
    alert = df["score"] >= thr
    fraud = df["isFraud"] == 1
    w = df["weight"]
    tp, fp = w[alert & fraud].sum(), w[alert & ~fraud].sum()
    fn = w[~alert & fraud].sum()
    missed_value = df.loc[~alert & fraud, "amount"].sum()
    return {
        "alertes": tp + fp,
        "précision": tp / max(tp + fp, 1),
        "rappel": tp / max(tp + fn, 1),
        "montant_bloqué": df.loc[alert & fraud, "amount"].sum(),
        "montant_fraudé": df.loc[fraud, "amount"].sum(),
        "coût": missed_value + fp * fp_cost,
    }


df, meta = load()

st.title("Détection de fraude dans les transactions mobile money")
st.caption(
    "⚠️ Données **simulées** (PaySim, Kaggle). Modèle : XGBoost sans variables de soldes, "
    "évalué sur la période de test (derniers 20 % des transactions, découpage temporel)."
)

with st.sidebar:
    st.header("Paramètres")
    fp_cost = st.number_input(
        "Coût d'une fausse alerte (unités PaySim)", min_value=0, value=int(meta["fp_cost"]), step=500,
        help="Contrôle par un analyste + gêne pour le client. Une fraude manquée coûte son montant.",
    )
    thr = st.slider("Seuil de décision", 0.0, 1.0, float(round(meta["threshold"], 3)), 0.001,
                    help=f"Seuil retenu par minimisation du coût sur la validation : {meta['threshold']:.3f}")

m = evaluate(df, thr, fp_cost)
c1, c2, c3, c4 = st.columns(4)
c1.metric("Alertes (période de test)", f"{m['alertes']:,.0f}".replace(",", " "))
c2.metric("Précision", f"{m['précision']:.1%}")
c3.metric("Rappel (fraudes détectées)", f"{m['rappel']:.1%}")
c4.metric("Montant fraudé bloqué", f"{m['montant_bloqué'] / m['montant_fraudé']:.1%}")

left, right = st.columns(2)
with left:
    st.subheader("Coût total selon le seuil")
    grid = np.linspace(0.01, 0.99, 99)
    costs = [evaluate(df, t, fp_cost)["coût"] for t in grid]
    fig, ax = plt.subplots(figsize=(6, 3.5))
    ax.plot(grid, costs)
    ax.axvline(thr, color="red", lw=1, label="Seuil choisi")
    ax.set(xlabel="Seuil", ylabel="Coût (unités PaySim)", yscale="log")
    ax.legend()
    st.pyplot(fig)
    plt.close(fig)
with right:
    st.subheader("Distribution des scores")
    fig, ax = plt.subplots(figsize=(6, 3.5))
    bins = np.linspace(0, 1, 41)
    ax.hist(df.loc[df.isFraud == 0, "score"], bins=bins, weights=df.loc[df.isFraud == 0, "weight"],
            alpha=0.6, label="Légitime", log=True)
    ax.hist(df.loc[df.isFraud == 1, "score"], bins=bins, alpha=0.6, label="Fraude", log=True)
    ax.axvline(thr, color="red", lw=1)
    ax.set(xlabel="Score du modèle", ylabel="Transactions (log)")
    ax.legend()
    st.pyplot(fig)
    plt.close(fig)

st.subheader("Alertes les plus risquées")
alerts = df[df["score"] >= thr].sort_values("score", ascending=False)
st.dataframe(
    alerts[["step", "type", "amount", "nameDest", "dest_prev_count", "score", "isFraud", "isFlaggedFraud"]]
    .head(200)
    .rename(columns={"amount": "montant", "nameDest": "bénéficiaire", "dest_prev_count": "historique bénéficiaire",
                     "isFraud": "fraude réelle", "isFlaggedFraud": "règle existante"}),
    width="stretch",
)
st.caption("Échantillon exporté : toutes les fraudes du test et 3,5 % des transactions légitimes, "
           "repondérées pour retrouver les volumes réels. Le nombre d'alertes et la précision sont donc "
           "des estimations (les chiffres exacts figurent dans le README).")
