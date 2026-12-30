"""Invariant tests for the Demand Forecasting & Inventory Lab outputs.

Run from the project root after `python src/train.py`:
    pytest -q
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "outputs"
TABLES = OUT / "tables"
METRICS = json.loads((OUT / "metrics.json").read_text())
QUALITY = json.loads((ROOT / "data" / "processed" / "data_quality.json").read_text())

FOLDS = pd.read_csv(TABLES / "backtest_folds.csv")
COMP = pd.read_csv(TABLES / "model_comparison.csv")
VAL = pd.read_csv(TABLES / "validation_forecast.csv", parse_dates=["Date"])
TEST = pd.read_csv(TABLES / "test_forecast.csv", parse_dates=["Date"])
SUMMARY = pd.read_csv(TABLES / "store_forecast_summary.csv")
CURVE = pd.read_csv(TABLES / "inventory_curve.csv")
LT = pd.read_csv(TABLES / "inventory_leadtime.csv")
INV_STORES = pd.read_csv(TABLES / "inventory_store_default.csv")
ERRORS = pd.read_csv(TABLES / "error_by_dimension.csv")
IMP = pd.read_csv(TABLES / "feature_importance.csv")
DAILY = pd.read_csv(TABLES / "eda_daily.csv")
DOW = pd.read_csv(TABLES / "eda_day_of_week.csv")
MONTH = pd.read_csv(TABLES / "eda_month.csv")


def test_etl_counts_and_dates():
    assert QUALITY["raw"]["train_rows"] == 1_017_209
    assert QUALITY["raw"]["train_stores"] == 1_115
    assert QUALITY["raw"]["test_rows"] == 41_088
    assert QUALITY["raw"]["test_stores"] == 856
    assert QUALITY["open_days"]["train_open_rows"] == 844_392
    assert QUALITY["open_days"]["train_open_with_sales_rows"] == 844_338
    assert QUALITY["open_days"]["open_share_pct"] == pytest.approx(83.0, abs=0.1)
    assert QUALITY["raw"]["test_start"] == "2015-08-01"
    assert QUALITY["raw"]["test_end"] == "2015-09-17"


def test_backtest_design_is_rolling_origin():
    assert len(FOLDS) == 3
    for _, r in FOLDS.iterrows():
        span = (pd.Timestamp(r["valid_end"]) - pd.Timestamp(r["valid_start"])).days
        assert span == 41  # 42 inclusive days
    assert FOLDS["valid_end"].iloc[-1] == "2015-07-31"
    assert FOLDS["train_rows"].is_monotonic_increasing
    # each fold trains on less data than exists before its window
    assert (FOLDS["train_rows"] <= FOLDS["history_rows"]).all()
    assert (FOLDS["refit_trees"] >= FOLDS["inner_best_iter"]).all()


def test_models_beat_baselines_on_every_fold():
    assert len(COMP) == 3
    for c in ["rmspe_fold1", "rmspe_fold2", "rmspe_fold3"]:
        assert (FOLDS["lgbm_rmspe"] < FOLDS["ridge_rmspe"]).all()
        assert (FOLDS["lgbm_rmspe"] < FOLDS["naive_rmspe"]).all()
    assert FOLDS["lgbm_rmspe"].mean() == pytest.approx(METRICS["backtest"]["lgbm_rmspe_mean"], abs=1e-4)
    assert 0.10 < METRICS["backtest"]["lgbm_rmspe_mean"] < 0.16
    assert METRICS["backtest"]["lgbm_vs_naive_improvement_pct"] > 30
    assert METRICS["backtest"]["lgbm_rmspe_fold3"] == pytest.approx(0.1224, abs=0.002)
    assert 0 < FOLDS["lgbm_wmape"].mean() < FOLDS["lgbm_rmspe"].mean() < 1


def test_validation_forecast_is_complete_and_consistent():
    assert len(VAL) == 1115 * 42
    assert VAL["Store"].nunique() == 1115
    assert VAL["Date"].nunique() == 42
    closed = VAL.loc[VAL["Open"] == 0]
    assert (closed["Forecast"] == 0).all()
    open_ = VAL.loc[VAL["Open"] == 1]
    assert open_["Forecast"].ge(0).all()
    assert (open_["Sales"] >= 0).all()
    rmspe = np.sqrt(np.mean(((open_.loc[open_["Sales"] > 0, "Forecast"] - open_.loc[open_["Sales"] > 0, "Sales"])
                             / open_.loc[open_["Sales"] > 0, "Sales"]) ** 2))
    assert rmspe == pytest.approx(0.1224, abs=0.003)


def test_test_forecast_invariants():
    assert len(TEST) == 41_088
    assert TEST["Store"].nunique() == 856
    assert TEST["Date"].nunique() == 48
    assert TEST["Id"].is_unique
    assert not TEST.duplicated(["Store", "Date"]).any()
    assert TEST["Date"].min() == pd.Timestamp("2015-08-01")
    assert TEST["Date"].max() == pd.Timestamp("2015-09-17")
    assert (TEST.loc[TEST["Open"] == 0, "Forecast"] == 0).all()
    open_ = TEST.loc[TEST["Open"] == 1]
    assert (open_["Forecast"] > 0).all()
    assert 4_000 < open_["Forecast"].mean() < 10_000
    assert TEST["Forecast"].sum() == pytest.approx(METRICS["test_forecast"]["total_forecast_sales"], abs=5)


def test_store_summary_and_eda_tables():
    assert len(SUMMARY) == 856
    assert SUMMARY["Store"].is_unique
    assert SUMMARY["expected_growth_pct"].notna().all()
    assert SUMMARY["expected_growth_pct"].between(-50, 50).all()
    assert len(DAILY) > 900
    assert set(DOW["DayOfWeek"]) == set(range(1, 8))
    assert 12 <= len(DOW) <= 14  # Sunday has no promo days (only 33 stores ever open on Sunday)
    assert len(MONTH) == 12
    assert DOW.loc[DOW["Promo"] == 1, "mean_sales"].mean() > DOW.loc[DOW["Promo"] == 0, "mean_sales"].mean()
    assert MONTH.loc[MONTH["Month"] == 12, "mean_sales"].iloc[0] == MONTH["mean_sales"].max()


def test_inventory_default_and_curve_monotonicity():
    d = METRICS["inventory"]["default_summary"]
    assert d["fill_rate_pct"] > 99.0
    assert d["stockout_days_pct"] < 2.0
    assert d["total_cost_pct_of_demand"] == pytest.approx(d["holding_cost_pct_of_demand"] + d["lost_margin_pct_of_demand"], abs=0.02)
    assert 20 < d["net_contribution_pct_of_demand"] < 25.1
    assert d["avg_inventory_days"] == pytest.approx(5.3, abs=0.2)
    assert len(INV_STORES) == 1115
    # curve monotonicity in service level
    c = CURVE.sort_values("service_level_target_pct")
    assert c["holding_cost_pct_of_demand"].is_monotonic_increasing
    assert c["lost_margin_pct_of_demand"].is_monotonic_decreasing
    assert c["fill_rate_pct"].is_monotonic_increasing
    assert c["avg_inventory_days"].is_monotonic_increasing
    row95 = c.loc[np.isclose(c["service_level_target_pct"], 95)].iloc[0]
    assert row95["fill_rate_pct"] == pytest.approx(d["fill_rate_pct"], abs=0.01)
    # lead time is the lever: inventory days rise with lead time
    assert (LT["avg_inventory_days"] > 0).all()
    for sl, g in LT.groupby("service_level_target_pct"):
        g = g.sort_values("lead_time_days")
        assert g["avg_inventory_days"].is_monotonic_increasing
    l2 = LT.loc[(LT["lead_time_days"] == 2) & np.isclose(LT["service_level_target_pct"], 95)].iloc[0]
    l14 = LT.loc[(LT["lead_time_days"] == 14) & np.isclose(LT["service_level_target_pct"], 95)].iloc[0]
    assert l14["avg_inventory_days"] > l2["avg_inventory_days"] * 1.5
    assert l14["total_cost_pct_of_demand"] > l2["total_cost_pct_of_demand"]


def test_error_analysis_and_importance():
    assert set(ERRORS["dimension"]) == {"DayOfWeek", "Promo", "StoreType", "Assortment", "Month"}
    assert (ERRORS["rmspe_pct"] > 0).all()
    assert len(ERRORS.loc[ERRORS["dimension"] == "DayOfWeek"]) == 7
    assert len(IMP) == METRICS["dataset"]["features"]
    assert IMP["gain"].is_monotonic_decreasing
    assert IMP["feature"].iloc[0] == "STORE_LOG_SALES_MEAN"
    assert IMP["gain_share_pct"].sum() == pytest.approx(100.0, abs=0.5)
    assert IMP.loc[IMP["feature"] == "Promo", "gain_share_pct"].iloc[0] > 5
