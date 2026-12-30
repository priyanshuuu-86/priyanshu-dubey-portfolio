"""Shared paths and constants for the Credit Risk Lab (Home Credit Default Risk)."""
from __future__ import annotations

from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA_RAW = ROOT / "data" / "raw"
DATA_PROCESSED = ROOT / "data" / "processed"
OUTPUTS = ROOT / "outputs"
FIGURES = OUTPUTS / "figures"
TABLES = OUTPUTS / "tables"
MODELS = ROOT / "models"

TARGET = "TARGET"
ID_COL = "SK_ID_CURR"

# Reproducibility
RANDOM_STATE = 42
TEST_SIZE = 0.20
N_FOLDS = 5

# Scorecard scaling: score = BASE_SCORE - PDO * ln(odds / BASE_ODDS)
# Higher score = lower risk. 20 points doubles the odds of being a good borrower.
BASE_SCORE = 600
BASE_ODDS = 50.0      # good:bad odds at base score (≈ 1.96% default)
PDO = 20.0

# Risk bands on predicted probability of default (PD). Calibrated on the holdout.
RISK_BANDS = [
    ("A · Very low", 0.00, 0.04),
    ("B · Low", 0.04, 0.08),
    ("C · Moderate", 0.08, 0.15),
    ("D · Elevated", 0.15, 0.30),
    ("E · High", 0.30, 1.01),
]

# Decision simulator defaults (per approved loan, in currency units)
DEFAULT_MARGIN = 0.12      # expected interest/ fee margin as a share of loan principal
DEFAULT_LGD = 0.60         # loss given default as a share of loan principal
DEFAULT_LOAN = 100_000.0   # average principal per loan
DEFAULT_APPROVE_PD = 0.12  # approve if predicted PD <= this threshold

# Holdout sample stored (with SHAP explanations) so the Streamlit app runs without the model
EXPLAIN_SAMPLE = 3_000
SHAP_GLOBAL_SAMPLE = 3_000
