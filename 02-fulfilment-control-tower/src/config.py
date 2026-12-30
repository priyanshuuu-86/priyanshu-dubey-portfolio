"""Shared configuration for the Olist Fulfilment & CX Control Tower."""
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_RAW = PROJECT_ROOT / "data" / "raw"
DATA_PROCESSED = PROJECT_ROOT / "data" / "processed"
OUTPUTS = PROJECT_ROOT / "outputs"
FIGURES = OUTPUTS / "figures"
TABLES = OUTPUTS / "tables"
SQL_DIR = PROJECT_ROOT / "sql"

# Full months only: the dataset fades out after Aug 2018 (Sept/Oct are partial).
LAST_COMPLETE_MONTH = "2018-08"
# Orders purchased on/before this date have a full 180-day repurchase window.
REPEAT_MATURITY_CUTOFF = "2018-03-31 23:59:59"
REPEAT_WINDOW_DAYS = 180
MIN_SELLER_ORDERS = 30  # minimum volume for seller scorecard rankings
