"""Project-wide paths and constants.

Paths can be overridden with environment variables (useful for tests on a small
synthetic file): PAYSIM_CSV, PAYSIM_PARQUET, FIGURES_DIR.
"""
import os
from pathlib import Path

SEED = 42

ROOT = Path(__file__).resolve().parents[1]
DATA_RAW = Path(os.environ.get("PAYSIM_CSV", ROOT / "data" / "raw" / "paysim.csv"))
DATA_PARQUET = Path(
    os.environ.get("PAYSIM_PARQUET", ROOT / "data" / "processed" / "paysim.parquet")
)
FIGURES_DIR = Path(os.environ.get("FIGURES_DIR", ROOT / "reports" / "figures"))
MODELS_DIR = ROOT / "models"

TARGET = "isFraud"
RULE_COLUMN = "isFlaggedFraud"

# Footnote added to every figure: the data is simulated.
DATA_CAPTION = "Source : PaySim (Kaggle) – transactions mobile money SIMULÉES"
