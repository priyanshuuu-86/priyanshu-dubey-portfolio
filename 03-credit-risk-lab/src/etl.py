"""ETL for the Credit Risk Lab (Home Credit Default Risk).

Raw inputs (not committed — see README for the Kaggle download):
    data/raw/application_train.csv       307,511 applications × 122 columns
    data/raw/bureau.csv                  1,716,428 prior credits at other lenders
    data/raw/previous_application.csv    1,670,214 previous Home Credit applications

Outputs:
    data/processed/application_features.parquet
    data/processed/data_quality.json

Run:
    python src/etl.py
"""
from __future__ import annotations

import json
import time
import warnings

import numpy as np
import pandas as pd

from config import DATA_PROCESSED, DATA_RAW, TARGET

warnings.filterwarnings("ignore")

SENTINEL_DAYS_EMPLOYED = 365243


def load_application() -> tuple[pd.DataFrame, dict]:
    app = pd.read_csv(DATA_RAW / "application_train.csv")
    q: dict = {"raw_rows": int(len(app)), "raw_columns": int(app.shape[1])}
    q["target_default_rate_pct"] = round(float(100 * app[TARGET].mean()), 2)
    q["defaults"] = int(app[TARGET].sum())

    # --- Sentinels and unusable category codes -------------------------------
    sentinel = app["DAYS_EMPLOYED"] == SENTINEL_DAYS_EMPLOYED
    q["days_employed_sentinel"] = int(sentinel.sum())
    app["FLAG_DAYS_EMPLOYED_ANOMALY"] = sentinel.astype(int)
    app["DAYS_EMPLOYED"] = app["DAYS_EMPLOYED"].replace(SENTINEL_DAYS_EMPLOYED, np.nan)
    q["gender_xna"] = int((app["CODE_GENDER"] == "XNA").sum())
    app["CODE_GENDER"] = app["CODE_GENDER"].replace("XNA", np.nan)
    app["ORGANIZATION_TYPE"] = app["ORGANIZATION_TYPE"].replace("XNA", np.nan)

    # --- Derived ratios a credit analyst would build ------------------------
    app["AGE_YEARS"] = -app["DAYS_BIRTH"] / 365.25
    app["EMPLOYED_YEARS"] = -app["DAYS_EMPLOYED"] / 365.25
    app["CREDIT_INCOME_RATIO"] = app["AMT_CREDIT"] / app["AMT_INCOME_TOTAL"]
    app["ANNUITY_INCOME_RATIO"] = app["AMT_ANNUITY"] / app["AMT_INCOME_TOTAL"]
    app["CREDIT_TERM_MONTHS"] = app["AMT_CREDIT"] / app["AMT_ANNUITY"]
    app["INCOME_PER_PERSON"] = app["AMT_INCOME_TOTAL"] / app["CNT_FAM_MEMBERS"].replace(0, np.nan)
    app["GOODS_CREDIT_DIFF"] = app["AMT_GOODS_PRICE"] - app["AMT_CREDIT"]
    app["DOWN_PAYMENT_RATIO"] = app["GOODS_CREDIT_DIFF"] / app["AMT_GOODS_PRICE"]

    ext = app[["EXT_SOURCE_1", "EXT_SOURCE_2", "EXT_SOURCE_3"]]
    app["EXT_SOURCE_MEAN"] = ext.mean(axis=1)
    app["EXT_SOURCE_MIN"] = ext.min(axis=1)
    app["EXT_SOURCE_COUNT"] = ext.notna().sum(axis=1)

    q["derived_features"] = [
        "AGE_YEARS", "EMPLOYED_YEARS", "CREDIT_INCOME_RATIO", "ANNUITY_INCOME_RATIO",
        "CREDIT_TERM_MONTHS", "INCOME_PER_PERSON", "GOODS_CREDIT_DIFF", "DOWN_PAYMENT_RATIO",
        "EXT_SOURCE_MEAN", "EXT_SOURCE_MIN", "EXT_SOURCE_COUNT", "FLAG_DAYS_EMPLOYED_ANOMALY",
    ]
    return app, q


def build_bureau_features() -> tuple[pd.DataFrame, dict]:
    usecols = [
        "SK_ID_CURR", "SK_ID_BUREAU", "CREDIT_ACTIVE", "DAYS_CREDIT", "CREDIT_DAY_OVERDUE",
        "AMT_CREDIT_MAX_OVERDUE", "CNT_CREDIT_PROLONG", "AMT_CREDIT_SUM",
        "AMT_CREDIT_SUM_DEBT", "AMT_CREDIT_SUM_OVERDUE", "CREDIT_TYPE",
    ]
    b = pd.read_csv(DATA_RAW / "bureau.csv", usecols=usecols)
    info = {"rows": int(len(b)), "customers": int(b["SK_ID_CURR"].nunique())}
    b["IS_ACTIVE"] = b["CREDIT_ACTIVE"].eq("Active")
    b["IS_OVERDUE"] = b["CREDIT_DAY_OVERDUE"].gt(0)

    agg = b.groupby("SK_ID_CURR").agg(
        BUREAU_CREDITS_COUNT=("SK_ID_BUREAU", "count"),
        BUREAU_ACTIVE_COUNT=("IS_ACTIVE", "sum"),
        BUREAU_CLOSED_COUNT=("CREDIT_ACTIVE", lambda s: int(s.eq("Closed").sum())),
        BUREAU_OVERDUE_COUNT=("IS_OVERDUE", "sum"),
        BUREAU_AMT_CREDIT_SUM=("AMT_CREDIT_SUM", "sum"),
        BUREAU_AMT_DEBT_SUM=("AMT_CREDIT_SUM_DEBT", "sum"),
        BUREAU_AMT_OVERDUE_SUM=("AMT_CREDIT_SUM_OVERDUE", "sum"),
        BUREAU_AMT_MAX_OVERDUE=("AMT_CREDIT_MAX_OVERDUE", "max"),
        BUREAU_DAYS_OVERDUE_MAX=("CREDIT_DAY_OVERDUE", "max"),
        BUREAU_DAYS_CREDIT_MEAN=("DAYS_CREDIT", "mean"),
        BUREAU_DAYS_CREDIT_MAX=("DAYS_CREDIT", "max"),
        BUREAU_DAYS_SINCE_LAST=("DAYS_CREDIT", "max"),
        BUREAU_PROLONG_SUM=("CNT_CREDIT_PROLONG", "sum"),
        BUREAU_ACTIVE_RATIO=("IS_ACTIVE", "mean"),
    )
    # Credit-type mix (one column each for the main products)
    mix = (
        pd.crosstab(b["SK_ID_CURR"], b["CREDIT_TYPE"])
        .reindex(columns=["Consumer credit", "Credit card", "Car loan", "Mortgage"], fill_value=0)
        .add_prefix("BUREAU_TYPE_")
    )
    mix.columns = ["BUREAU_CONSUMER_CREDIT_COUNT", "BUREAU_CREDIT_CARD_COUNT",
                   "BUREAU_CAR_LOAN_COUNT", "BUREAU_MORTGAGE_COUNT"]
    out = agg.join(mix, how="left").reset_index()
    out["BUREAU_DEBT_TO_CREDIT"] = out["BUREAU_AMT_DEBT_SUM"] / out["BUREAU_AMT_CREDIT_SUM"].replace(0, np.nan)
    out["BUREAU_OVERDUE_RATIO"] = out["BUREAU_OVERDUE_COUNT"] / out["BUREAU_CREDITS_COUNT"]
    info["features"] = int(out.shape[1] - 1)
    return out, info


def build_previous_features() -> tuple[pd.DataFrame, dict]:
    usecols = [
        "SK_ID_CURR", "NAME_CONTRACT_STATUS", "NAME_CONTRACT_TYPE", "AMT_APPLICATION",
        "AMT_CREDIT", "AMT_ANNUITY", "AMT_DOWN_PAYMENT", "CNT_PAYMENT", "DAYS_DECISION",
    ]
    p = pd.read_csv(DATA_RAW / "previous_application.csv", usecols=usecols)
    info = {"rows": int(len(p)), "customers": int(p["SK_ID_CURR"].nunique())}
    p["IS_APPROVED"] = p["NAME_CONTRACT_STATUS"].eq("Approved")
    p["IS_REFUSED"] = p["NAME_CONTRACT_STATUS"].eq("Refused")
    p["IS_CANCELED"] = p["NAME_CONTRACT_STATUS"].eq("Canceled")
    p["IS_CASH"] = p["NAME_CONTRACT_TYPE"].eq("Cash loans")

    agg = p.groupby("SK_ID_CURR").agg(
        PREV_APPS_COUNT=("NAME_CONTRACT_STATUS", "count"),
        PREV_APPROVED_COUNT=("IS_APPROVED", "sum"),
        PREV_REFUSED_COUNT=("IS_REFUSED", "sum"),
        PREV_CANCELED_COUNT=("IS_CANCELED", "sum"),
        PREV_CASH_COUNT=("IS_CASH", "sum"),
        PREV_APPROVAL_RATE=("IS_APPROVED", "mean"),
        PREV_REFUSED_RATE=("IS_REFUSED", "mean"),
        PREV_AMT_APPLICATION_MEAN=("AMT_APPLICATION", "mean"),
        PREV_AMT_CREDIT_MEAN=("AMT_CREDIT", "mean"),
        PREV_AMT_CREDIT_SUM=("AMT_CREDIT", "sum"),
        PREV_AMT_ANNUITY_MEAN=("AMT_ANNUITY", "mean"),
        PREV_AMT_DOWN_PAYMENT_MEAN=("AMT_DOWN_PAYMENT", "mean"),
        PREV_CNT_PAYMENT_MEAN=("CNT_PAYMENT", "mean"),
        PREV_DAYS_SINCE_LAST=("DAYS_DECISION", "max"),
        PREV_DAYS_DECISION_MEAN=("DAYS_DECISION", "mean"),
    ).reset_index()
    agg["PREV_CREDIT_TO_APPLICATION"] = agg["PREV_AMT_CREDIT_MEAN"] / agg["PREV_AMT_APPLICATION_MEAN"].replace(0, np.nan)
    agg["PREV_DOWN_PAYMENT_RATIO"] = agg["PREV_AMT_DOWN_PAYMENT_MEAN"] / agg["PREV_AMT_CREDIT_MEAN"].replace(0, np.nan)
    info["features"] = int(agg.shape[1] - 1)
    return agg, info


def main() -> None:
    t0 = time.time()
    DATA_PROCESSED.mkdir(parents=True, exist_ok=True)

    print("Loading application_train ...", flush=True)
    app, quality = load_application()
    raw_rows = quality["raw_rows"]

    print("Aggregating bureau ...", flush=True)
    bureau, bureau_info = build_bureau_features()
    print("Aggregating previous_application ...", flush=True)
    prev, prev_info = build_previous_features()

    df = app.merge(bureau, on="SK_ID_CURR", how="left").merge(prev, on="SK_ID_CURR", how="left")
    assert len(df) == raw_rows, "merge changed row count — check duplicate keys"

    df["HAS_BUREAU_HISTORY"] = df["BUREAU_CREDITS_COUNT"].notna().astype(int)
    df["HAS_PREV_APPLICATION"] = df["PREV_APPS_COUNT"].notna().astype(int)
    for c in ["BUREAU_CREDITS_COUNT", "BUREAU_ACTIVE_COUNT", "BUREAU_OVERDUE_COUNT",
              "BUREAU_CONSUMER_CREDIT_COUNT", "BUREAU_CREDIT_CARD_COUNT", "BUREAU_CAR_LOAN_COUNT",
              "BUREAU_MORTGAGE_COUNT", "PREV_APPS_COUNT", "PREV_APPROVED_COUNT", "PREV_REFUSED_COUNT",
              "PREV_CANCELED_COUNT", "PREV_CASH_COUNT"]:
        df[c] = df[c].fillna(0).astype(int)

    quality["bureau"] = {
        **bureau_info,
        "coverage_pct": round(100 * df["HAS_BUREAU_HISTORY"].mean(), 1),
    }
    quality["previous_application"] = {
        **prev_info,
        "coverage_pct": round(100 * df["HAS_PREV_APPLICATION"].mean(), 1),
    }
    quality["final_rows"] = int(len(df))
    quality["final_columns"] = int(df.shape[1])
    quality["feature_columns"] = int(df.shape[1] - 2)  # exclude SK_ID_CURR + TARGET

    miss = df.isna().mean().mul(100).sort_values(ascending=False)
    quality["missing_top10_pct"] = {k: round(float(v), 1) for k, v in miss.head(10).items()}
    quality["columns_with_any_missing"] = int((miss > 0).sum())
    quality["categorical_columns"] = [
        c for c in df.columns if str(df[c].dtype) in ("object", "str") and c not in ("SK_ID_CURR",)
    ]
    quality["target_default_rate_pct"] = round(float(100 * df[TARGET].mean()), 2)

    out = DATA_PROCESSED / "application_features.parquet"
    df.to_parquet(out, index=False)
    (DATA_PROCESSED / "data_quality.json").write_text(json.dumps(quality, indent=2))

    print(f"Saved {out.name}: {df.shape[0]:,} rows × {df.shape[1]:,} cols in {time.time() - t0:.1f}s")
    summary = {k: v for k, v in quality.items() if k not in ("derived_features", "categorical_columns")}
    print(json.dumps(summary, indent=2))
    print("categoricals:", quality["categorical_columns"])


if __name__ == "__main__":
    main()
