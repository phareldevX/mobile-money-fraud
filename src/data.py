"""Loading PaySim with memory-friendly dtypes and splitting it in time."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from src.config import DATA_PARQUET, DATA_RAW, SEED, TARGET

# float32 halves memory versus float64; ~6.3M rows fit in well under 1 GB.
DTYPES = {
    "step": "int16",
    "type": "category",
    "amount": "float32",
    # pyarrow-backed strings use far less memory than Python objects.
    "nameOrig": "string[pyarrow]",
    "oldbalanceOrg": "float32",
    "newbalanceOrig": "float32",
    "nameDest": "string[pyarrow]",
    "oldbalanceDest": "float32",
    "newbalanceDest": "float32",
    "isFraud": "int8",
    "isFlaggedFraud": "int8",
}


def load_raw(path: Path | str = DATA_RAW, nrows: int | None = None) -> pd.DataFrame:
    """Read the raw PaySim CSV with optimised dtypes."""
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(
            f"{path} not found. Download Kaggle dataset 'ealaxi/paysim1' and save the CSV "
            "as data/raw/paysim.csv (see README)."
        )
    return pd.read_csv(path, dtype=DTYPES, nrows=nrows)


def load_data(
    raw_path: Path | str = DATA_RAW,
    parquet_path: Path | str = DATA_PARQUET,
    refresh: bool = False,
) -> pd.DataFrame:
    """Load PaySim, caching it as Parquet after the first (slow) CSV read."""
    parquet_path = Path(parquet_path)
    if parquet_path.exists() and not refresh:
        df = pd.read_parquet(parquet_path)
    else:
        df = load_raw(raw_path)
        parquet_path.parent.mkdir(parents=True, exist_ok=True)
        df.to_parquet(parquet_path, index=False)
    # Parquet round-trips category/int dtypes, but enforce them defensively.
    return df.astype({k: v for k, v in DTYPES.items() if k in df.columns})


def temporal_split(
    df: pd.DataFrame, test_frac: float = 0.2, time_col: str = "step"
) -> tuple[pd.DataFrame, pd.DataFrame, int]:
    """Split on time: earliest rows go to train, latest to test.

    The cut is placed on a step boundary so that roughly `1 - test_frac` of the
    *rows* end up in train. No transaction of a given step appears on both sides,
    which mimics training on the past and deploying on the future.

    Returns (train, test, cutoff_step) where test contains steps > cutoff_step.
    """
    counts = df[time_col].value_counts().sort_index()
    cum_share = counts.cumsum() / counts.sum()
    cutoff_step = int(cum_share[cum_share <= 1 - test_frac].index.max())
    train = df[df[time_col] <= cutoff_step]
    test = df[df[time_col] > cutoff_step]
    return train, test, cutoff_step


def subsample_negatives(
    df: pd.DataFrame, neg_per_pos: int = 50, target: str = TARGET, seed: int = SEED
) -> pd.DataFrame:
    """Keep every fraud and a random sample of non-frauds (prototyping only).

    Note: this changes the class prior, so precision on a subsampled set is
    optimistic. Always evaluate on the untouched test set.
    """
    pos = df[df[target] == 1]
    neg = df[df[target] == 0]
    n_neg = min(len(neg), neg_per_pos * len(pos))
    neg = neg.sample(n=n_neg, random_state=seed)
    return pd.concat([pos, neg]).sort_values("step", kind="stable")


def fraud_summary(df: pd.DataFrame, target: str = TARGET) -> pd.Series:
    """Basic size / fraud-rate figures for the README."""
    return pd.Series(
        {
            "transactions": len(df),
            "fraudes": int(df[target].sum()),
            "taux_fraude_%": round(100 * df[target].mean(), 4),
            "steps (heures)": int(df["step"].max()),
            "montant_total_fraude": float(np.round(df.loc[df[target] == 1, "amount"].sum(), 0)),
        }
    )
