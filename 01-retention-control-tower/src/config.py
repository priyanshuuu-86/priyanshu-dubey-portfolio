"""Shared configuration for the Retention Control Tower project."""
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_RAW = PROJECT_ROOT / "data" / "raw"
DATA_PROCESSED = PROJECT_ROOT / "data" / "processed"
OUTPUTS = PROJECT_ROOT / "outputs"
FIGURES = OUTPUTS / "figures"
TABLES = OUTPUTS / "tables"
SQL_DIR = PROJECT_ROOT / "sql"

RAW_XLSX = DATA_RAW / "online_retail_II.xlsx"
SHEETS = ["Year 2009-2010", "Year 2010-2011"]

# The dataset ends on 2011-12-09. Using the next day as the snapshot means
# recency = 1 for a customer who bought on the last day of data.
SNAPSHOT_AS_OF = "2011-12-09 23:59:59"
SNAPSHOT_DATE = "2011-12-10"

# Backtest: build risk scores using data through 2011-09-10, then observe
# whether customers bought in the following 90 days (2011-09-11 to 2011-12-09).
BACKTEST_AS_OF = "2011-09-10 23:59:59"

# Last complete month in the dataset (Dec 2011 only has 9 days of data).
LAST_COMPLETE_MONTH = "2011-11"
LAST_COMPLETE_CUTOFF = "2011-12-01"
