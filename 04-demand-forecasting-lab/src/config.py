"""Shared paths and constants for the Demand Forecasting & Inventory Lab (Rossmann)."""
from __future__ import annotations

from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA_RAW = ROOT / "data" / "raw"
DATA_PROCESSED = ROOT / "data" / "processed"
OUTPUTS = ROOT / "outputs"
FIGURES = OUTPUTS / "figures"
TABLES = OUTPUTS / "tables"
MODELS = ROOT / "models"

RANDOM_STATE = 42

# ---- Time design --------------------------------------------------------
# Train: 2013-01-01 .. 2015-07-31 · Kaggle test: 2015-08-01 .. 2015-09-17 (48 days, 856 stores)
TRAIN_END = "2015-07-31"
TEST_START = "2015-08-01"
TEST_END = "2015-09-17"

# Rolling-origin backtest: 3 folds, each a 42-day (6-week) forecast window, stepping back 42 days.
# Fold 3 = most recent = the "live" validation window; Fold 1 = earliest.
VALIDATION_DAYS = 42
N_BACKTEST_FOLDS = 3

# Store-profile features are computed from a store's history before the forecast window only.
RECENT_PROFILE_DAYS = 90

# ---- LightGBM -----------------------------------------------------------
LGBM_PARAMS = dict(
    n_estimators=3000,
    learning_rate=0.05,
    num_leaves=63,
    min_child_samples=40,
    subsample=0.9,
    subsample_freq=1,
    colsample_bytree=0.8,
    reg_alpha=0.1,
    reg_lambda=1.0,
    n_jobs=10,
    random_state=RANDOM_STATE,
    verbosity=-1,
)
EARLY_STOPPING_ROUNDS = 100

# ---- Inventory simulator defaults ---------------------------------------
# Demand is measured in sales-value units (the dataset's anonymised currency).
DEFAULT_SERVICE_LEVEL = 0.95       # cycle service level target
DEFAULT_LEAD_TIME_DAYS = 7         # supplier lead time (days)
DEFAULT_REVIEW_PERIOD_DAYS = 7     # how often the store reviews and orders
DEFAULT_HOLDING_RATE_DAILY = 0.0005  # ~18% per year of inventory value
DEFAULT_MARGIN = 0.25              # gross margin as a share of sales
SERVICE_LEVEL_GRID = [0.80, 0.85, 0.90, 0.95, 0.97, 0.99, 0.995]
