"""ETL for the Rossmann Demand Forecasting & Inventory Lab.

Raw inputs (not committed — see README for the Kaggle download):
    data/raw/train.csv   1,017,209 rows · 1,115 stores · 2013-01-01 .. 2015-07-31
    data/raw/test.csv      41,088 rows ·   856 stores · 2015-08-01 .. 2015-09-17
    data/raw/store.csv      1,115 stores metadata

Outputs:
    data/processed/train_base.parquet    train + cleaned store metadata + calendar features
    data/processed/test_base.parquet     test  + cleaned store metadata + calendar features
    data/processed/data_quality.json

Run:
    python src/etl.py
"""
from __future__ import annotations

import calendar
import json
import time
import warnings
from datetime import date as _date

import numpy as np
import pandas as pd

from config import DATA_PROCESSED, DATA_RAW

warnings.filterwarnings("ignore")

STATE_HOLIDAY_MAP = {"0": "0", "0.0": "0", "0.00": "0"}  # 'a','b','c' stay as-is


def clean_store() -> pd.DataFrame:
    st = pd.read_csv(DATA_RAW / "store.csv")
    st["StoreType"] = st["StoreType"].astype(str)
    st["Assortment"] = st["Assortment"].astype(str)
    st["PromoInterval"] = st["PromoInterval"].fillna("")
    # Promo2 start date from ISO year + week (Monday of that week)
    def promo2_start(row):
        if pd.isna(row["Promo2SinceYear"]) or pd.isna(row["Promo2SinceWeek"]):
            return pd.NaT
        try:
            return pd.Timestamp(_date.fromisocalendar(int(row["Promo2SinceYear"]), int(row["Promo2SinceWeek"]), 1))
        except ValueError:
            return pd.NaT
    st["Promo2StartDate"] = st.apply(promo2_start, axis=1)
    return st


def add_calendar_and_store(df: pd.DataFrame, st: pd.DataFrame) -> pd.DataFrame:
    d = df.merge(st.drop(columns=["Promo2StartDate"]).assign(Promo2Start=st["Promo2StartDate"]), on="Store", how="left")
    d["Date"] = pd.to_datetime(d["Date"])
    iso = d["Date"].dt.isocalendar()
    d["Year"] = d["Date"].dt.year
    d["Month"] = d["Date"].dt.month
    d["Day"] = d["Date"].dt.day
    d["WeekOfYear"] = iso["week"].astype(int)
    d["DayOfYear"] = d["Date"].dt.dayofyear
    d["IsMonthStart"] = (d["Day"] == 1).astype(int)
    d["IsMonthEnd"] = d["Date"].dt.is_month_end.astype(int)
    d["IsQuarterEnd"] = d["Date"].dt.is_quarter_end.astype(int)

    # Months since the nearest competitor opened (0 once open; NaN if never recorded)
    comp_months = (d["Year"] * 12 + d["Month"]) - (d["CompetitionOpenSinceYear"] * 12 + d["CompetitionOpenSinceMonth"])
    d["CompetitionOpenMonths"] = comp_months.clip(lower=0)
    d["HasCompetitionInfo"] = d["CompetitionOpenMonths"].notna().astype(int)

    # Promo2 tenure and whether the current calendar month is a Promo2 month
    in_interval = pd.Series(False, index=d.index)
    for m in range(1, 13):
        abbr = calendar.month_abbr[m]
        in_interval |= (d["Month"] == m) & d["PromoInterval"].str.contains(abbr, regex=False)
    d["IsPromo2Month"] = ((d["Promo2"] == 1) & in_interval & (d["Date"] >= d["Promo2Start"])).astype(int)
    d["Promo2OpenMonths"] = np.where(
        d["Promo2"] == 1, ((d["Date"] - d["Promo2Start"]).dt.days / 30.44).clip(lower=0), np.nan
    )
    d["Promo2Running"] = (d["Promo2OpenMonths"].notna() & (d["Promo2OpenMonths"] >= 0)).astype(int)
    d["Promo2"] = d["Promo2"].astype(int)

    # Cleaning: StateHoliday mixed types ('0', 0, '0.0', 'a'...)
    d["StateHoliday"] = d["StateHoliday"].astype(str).replace(STATE_HOLIDAY_MAP)
    d["StateHoliday"] = d["StateHoliday"].where(d["StateHoliday"].isin(["0", "a", "b", "c"]), "0")

    # A small number of stores are closed on Sundays; some open on Sundays. Flag store closure pattern.
    return d


def main() -> None:
    t0 = time.time()
    DATA_PROCESSED.mkdir(parents=True, exist_ok=True)

    st = clean_store()
    train = pd.read_csv(DATA_RAW / "train.csv", parse_dates=["Date"], dtype={"StateHoliday": str})
    test = pd.read_csv(DATA_RAW / "test.csv", parse_dates=["Date"], dtype={"StateHoliday": str})

    train = add_calendar_and_store(train, st)
    test = add_calendar_and_store(test, st)

    train.to_parquet(DATA_PROCESSED / "train_base.parquet", index=False)
    test.to_parquet(DATA_PROCESSED / "test_base.parquet", index=False)
    st.to_parquet(DATA_PROCESSED / "store_clean.parquet", index=False)

    open_sales = train[(train["Open"] == 1) & (train["Sales"] > 0)]
    quality = {
        "raw": {
            "train_rows": int(len(train)),
            "train_stores": int(train["Store"].nunique()),
            "train_start": str(train["Date"].min().date()),
            "train_end": str(train["Date"].max().date()),
            "test_rows": int(len(test)),
            "test_stores": int(test["Store"].nunique()),
            "test_start": str(test["Date"].min().date()),
            "test_end": str(test["Date"].max().date()),
            "stores": int(len(st)),
        },
        "open_days": {
            "train_open_rows": int((train["Open"] == 1).sum()),
            "train_closed_rows": int((train["Open"] == 0).sum()),
            "open_share_pct": round(100 * float(train["Open"].mean()), 1),
            "open_but_zero_sales_rows": int(((train["Open"] == 1) & (train["Sales"] == 0)).sum()),
            "train_open_with_sales_rows": int(len(open_sales)),
            "test_open_rows": int((test["Open"] == 1).sum()),
            "test_open_share_pct": round(100 * float(test["Open"].mean()), 1),
            "stores_open_sunday_rows": int((open_sales["DayOfWeek"] == 7).sum()),
            "stores_ever_open_sunday": int(open_sales.loc[open_sales["DayOfWeek"] == 7, "Store"].nunique()),
            "total_stores_in_train": int(train["Store"].nunique()),
        },
        "sales": {
            "mean_open": round(float(open_sales["Sales"].mean()), 1),
            "median_open": round(float(open_sales["Sales"].median()), 1),
            "p95_open": round(float(open_sales["Sales"].quantile(0.95)), 1),
            "max_open": int(open_sales["Sales"].max()),
            "zero_sales_all_rows_pct": round(100 * float((train["Sales"] == 0).mean()), 1),
        },
        "store_metadata_missing": {
            c: int(st[c].isna().sum()) for c in st.columns if st[c].isna().any()
        },
        "state_holiday_counts": {k: int(v) for k, v in train["StateHoliday"].value_counts().items()},
        "promo_share_pct": round(100 * float(train.loc[train["Open"] == 1, "Promo"].mean()), 1),
        "store_types": {k: int(v) for k, v in st["StoreType"].value_counts().items()},
    }
    (DATA_PROCESSED / "data_quality.json").write_text(json.dumps(quality, indent=2))
    print(f"Saved train_base {train.shape}, test_base {test.shape} in {time.time() - t0:.1f}s")
    print(json.dumps(quality, indent=2))


if __name__ == "__main__":
    main()
