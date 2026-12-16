"""Feature engineering.

Two feature sets are built on purpose:

* ``sans_soldes``: what a payment operator knows without trusting the simulated
  balance columns (amount, time, transaction type, history of the beneficiary).
* ``avec_soldes``: the same plus the balance columns and balance inconsistencies.

In PaySim the balance columns are a known leakage risk: the simulator writes them
in a way that almost encodes the label (fraud empties the origin account, and
many destination balances stay at 0 for frauds). Comparing both sets shows how
much of the performance comes from that artefact.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

# In PaySim, fraud only occurs in these two transaction types.
FRAUD_TYPES = ["TRANSFER", "CASH_OUT"]

BASE_FEATURES = [
    "log_amount",
    "is_transfer",
    "hour_of_day",
    "dest_prev_count",
    "dest_prev_log_amount",
    "dest_is_new",
]

BALANCE_FEATURES = [
    "oldbalanceOrg",
    "newbalanceOrig",
    "oldbalanceDest",
    "newbalanceDest",
    "err_balance_orig",
    "err_balance_dest",
    "orig_emptied",
    "dest_balances_zero",
    "amount_to_balance",
]

FEATURE_SETS = {
    "sans_soldes": BASE_FEATURES,
    "avec_soldes": BASE_FEATURES + BALANCE_FEATURES,
}

# French labels for figures and SHAP plots.
FEATURE_LABELS = {
    "log_amount": "log(montant)",
    "is_transfer": "Transfert (1) ou retrait CASH_OUT (0)",
    "hour_of_day": "Heure de la journée",
    "dest_prev_count": "Nb transactions passées du bénéficiaire",
    "dest_prev_log_amount": "log(montants passés reçus par le bénéficiaire)",
    "dest_is_new": "Bénéficiaire jamais vu",
    "oldbalanceOrg": "Solde émetteur avant",
    "newbalanceOrig": "Solde émetteur après",
    "oldbalanceDest": "Solde bénéficiaire avant",
    "newbalanceDest": "Solde bénéficiaire après",
    "err_balance_orig": "Écart de solde émetteur",
    "err_balance_dest": "Écart de solde bénéficiaire",
    "orig_emptied": "Compte émetteur vidé",
    "dest_balances_zero": "Soldes bénéficiaire nuls",
    "amount_to_balance": "Montant / solde émetteur",
}


def restrict_to_fraud_types(df: pd.DataFrame) -> pd.DataFrame:
    """Keep only TRANSFER and CASH_OUT, the only types where PaySim has fraud."""
    out = df[df["type"].isin(FRAUD_TYPES)].copy()
    if isinstance(out["type"].dtype, pd.CategoricalDtype):
        out["type"] = out["type"].cat.remove_unused_categories()
    return out


def add_destination_history(df: pd.DataFrame) -> pd.DataFrame:
    """Past activity of each beneficiary, computed only from earlier rows.

    Rows are processed in time order and each value uses strictly previous
    transactions, so no information from the future leaks into a feature.
    """
    df = df.sort_values("step", kind="stable")
    grp = df.groupby("nameDest", sort=False, observed=True)
    df["dest_prev_count"] = grp.cumcount().astype("int32")
    prev_amount = grp["amount"].cumsum() - df["amount"]
    df["dest_prev_log_amount"] = np.log1p(prev_amount.clip(lower=0)).astype("float32")
    df["dest_is_new"] = (df["dest_prev_count"] == 0).astype("int8")
    return df


def add_base_features(df: pd.DataFrame) -> pd.DataFrame:
    df["log_amount"] = np.log1p(df["amount"]).astype("float32")
    df["is_transfer"] = (df["type"] == "TRANSFER").astype("int8")
    df["hour_of_day"] = (df["step"] % 24).astype("int8")  # 1 step = 1 hour
    # No absolute-time feature (day number): with a temporal split every test day
    # lies outside the training range, so it would only encode the fraud-rate drift.
    return df


def add_balance_features(df: pd.DataFrame) -> pd.DataFrame:
    amt = df["amount"]
    # In a consistent ledger both errors would be 0.
    df["err_balance_orig"] = (df["newbalanceOrig"] + amt - df["oldbalanceOrg"]).astype("float32")
    df["err_balance_dest"] = (df["oldbalanceDest"] + amt - df["newbalanceDest"]).astype("float32")
    df["orig_emptied"] = ((df["oldbalanceOrg"] > 0) & (df["newbalanceOrig"] == 0)).astype("int8")
    df["dest_balances_zero"] = (
        (df["oldbalanceDest"] == 0) & (df["newbalanceDest"] == 0) & (amt > 0)
    ).astype("int8")
    df["amount_to_balance"] = (amt / (df["oldbalanceOrg"] + 1.0)).astype("float32")
    return df


def build_features(df: pd.DataFrame, restrict_types: bool = True) -> pd.DataFrame:
    """Full feature pipeline. Run it on the whole dataset *before* the temporal
    split: every feature is either row-local or uses past rows only."""
    if restrict_types:
        df = restrict_to_fraud_types(df)
    else:
        df = df.copy()
    df = add_destination_history(df)
    df = add_base_features(df)
    df = add_balance_features(df)
    return df


def get_xy(df: pd.DataFrame, feature_set: str, target: str = "isFraud"):
    cols = FEATURE_SETS[feature_set]
    return df[cols], df[target].to_numpy()
