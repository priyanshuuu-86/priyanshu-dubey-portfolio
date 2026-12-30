"""Feature engineering for the Rossmann demand forecasting lab.

`add_store_profile(df, history)` only ever looks at `history` — the sales observed strictly BEFORE
the forecast window — so the same code can be used for rolling-origin backtests without leakage.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from config import RECENT_PROFILE_DAYS

DOW_NAMES = {1: "MON", 2: "TUE", 3: "WED", 4: "THU", 5: "FRI", 6: "SAT", 7: "SUN"}

PROFILE_COLS = (
    ["STORE_LOG_SALES_MEAN", "STORE_LOG_SALES_STD", "STORE_SALES_MEDIAN", "STORE_CUSTOMERS_MEAN",
     "STORE_SALES_PER_CUSTOMER", "STORE_PROMO_UPLIFT", "STORE_RECENT_LOG_DIFF", "STORE_OPEN_RATIO"]
    + [f"STORE_DOW{d}_LOGDIFF" for d in range(1, 8)]
)

BASE_NUM = [
    "DayOfWeek", "Month", "Day", "WeekOfYear", "DayOfYear", "Year",
    "IsMonthStart", "IsMonthEnd", "IsQuarterEnd",
    "Promo", "SchoolHoliday",
    "CompetitionDistance", "CompetitionOpenMonths", "HasCompetitionInfo",
    "Promo2", "Promo2OpenMonths", "Promo2Running", "IsPromo2Month",
]
BASE_CAT = ["StateHoliday", "StoreType", "Assortment"]
LGBM_FEATURES = BASE_NUM + BASE_CAT + PROFILE_COLS
LGBM_CATEGORICAL = ["StateHoliday", "StoreType", "Assortment"]
RIDGE_NUM = BASE_NUM + PROFILE_COLS
RIDGE_CAT = BASE_CAT
RIDGE_FEATURES = RIDGE_NUM + RIDGE_CAT
CATEGORY_LEVELS = {
    "StateHoliday": ["0", "a", "b", "c"],
    "StoreType": ["a", "b", "c", "d"],
    "Assortment": ["a", "b", "c"],
}


def _promo_uplift(h: pd.DataFrame) -> pd.Series:
    """Additive log-sales uplift of promo days vs non-promo days for each store."""
    g = h.groupby(["Store", "Promo"])["log_sales"].mean().unstack("Promo")
    uplift = g.get(1, pd.Series(index=g.index, dtype=float)) - g.get(0, pd.Series(index=g.index, dtype=float))
    return uplift


def compute_store_profile(history: pd.DataFrame) -> pd.DataFrame:
    """Store-level profile features from a history window (open days with sales > 0 only)."""
    h = history.loc[(history["Open"] == 1) & (history["Sales"] > 0),
                    ["Store", "Date", "Sales", "Customers", "Promo", "DayOfWeek", "Open"]].copy()
    h["log_sales"] = np.log1p(h["Sales"])

    g = h.groupby("Store")
    prof = pd.DataFrame({
        "STORE_LOG_SALES_MEAN": g["log_sales"].mean(),
        "STORE_LOG_SALES_STD": g["log_sales"].std(),
        "STORE_SALES_MEDIAN": g["Sales"].median(),
        "STORE_CUSTOMERS_MEAN": g["Customers"].mean(),
        "STORE_SALES_PER_CUSTOMER": g["Sales"].sum() / g["Customers"].sum().replace(0, np.nan),
        "STORE_OPEN_RATIO": g.size() / max((h["Date"].max() - h["Date"].min()).days, 1),
    })

    prof["STORE_PROMO_UPLIFT"] = _promo_uplift(h)

    # Recent vs overall (additive in log space): captures stores that are growing or shrinking
    cutoff = h["Date"].max() - pd.Timedelta(days=RECENT_PROFILE_DAYS)
    recent = h.loc[h["Date"] > cutoff].groupby("Store")["log_sales"].mean()
    prof["STORE_RECENT_LOG_DIFF"] = (recent - prof["STORE_LOG_SALES_MEAN"]).reindex(prof.index)

    # Store-specific day-of-week shape relative to the store's own average
    dow = h.groupby(["Store", "DayOfWeek"])["log_sales"].mean().unstack("DayOfWeek")
    for d in range(1, 8):
        col = f"STORE_DOW{d}_LOGDIFF"
        prof[col] = (dow[d] - prof["STORE_LOG_SALES_MEAN"]) if d in dow.columns else np.nan

    return prof.reset_index()


def add_store_profile(df: pd.DataFrame, history: pd.DataFrame) -> pd.DataFrame:
    """Left-join store-profile features computed from `history` only."""
    prof = compute_store_profile(history)
    out = df.merge(prof, on="Store", how="left")

    # Sensible defaults for stores with no/sparse history (none in this dataset, but keeps code honest)
    g_mean = float(np.log1p(history.loc[(history["Open"] == 1) & (history["Sales"] > 0), "Sales"]).mean())
    g_std = float(np.log1p(history.loc[(history["Open"] == 1) & (history["Sales"] > 0), "Sales"]).std())
    out["STORE_LOG_SALES_MEAN"] = out["STORE_LOG_SALES_MEAN"].fillna(g_mean)
    out["STORE_LOG_SALES_STD"] = out["STORE_LOG_SALES_STD"].fillna(g_std)
    out["STORE_SALES_MEDIAN"] = out["STORE_SALES_MEDIAN"].fillna(float(np.expm1(g_mean)))
    out["STORE_CUSTOMERS_MEAN"] = out["STORE_CUSTOMERS_MEAN"].fillna(0.0)
    out["STORE_SALES_PER_CUSTOMER"] = out["STORE_SALES_PER_CUSTOMER"].fillna(10.0)
    out["STORE_PROMO_UPLIFT"] = out["STORE_PROMO_UPLIFT"].fillna(0.0)
    out["STORE_RECENT_LOG_DIFF"] = out["STORE_RECENT_LOG_DIFF"].fillna(0.0)
    out["STORE_OPEN_RATIO"] = out["STORE_OPEN_RATIO"].fillna(0.85)
    for d in range(1, 8):
        out[f"STORE_DOW{d}_LOGDIFF"] = out[f"STORE_DOW{d}_LOGDIFF"].fillna(0.0)
    return out


def prepare_lgbm_frame(df: pd.DataFrame) -> pd.DataFrame:
    """Return the feature matrix for LightGBM with fixed categorical levels."""
    X = df[LGBM_FEATURES].copy()
    for c in LGBM_CATEGORICAL:
        X[c] = pd.Categorical(X[c].astype(str), categories=CATEGORY_LEVELS[c])
    return X


def prepare_ridge_frame(df: pd.DataFrame) -> pd.DataFrame:
    X = df[RIDGE_FEATURES].copy()
    for c in RIDGE_CAT:
        X[c] = X[c].astype(str)
    return X
