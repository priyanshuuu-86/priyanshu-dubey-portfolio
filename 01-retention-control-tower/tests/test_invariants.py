"""Invariant tests for the Retention Control Tower outputs.

Run from the project root after `python src/analysis.py`:
    pytest -q
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

TABLES = ROOT / "outputs" / "tables"
METRICS = json.loads((ROOT / "outputs" / "metrics.json").read_text())
FEATURES = pd.read_csv(TABLES / "customer_features.csv")
RISK = pd.read_csv(TABLES / "risk_summary.csv")
RFM = pd.read_csv(TABLES / "rfm_summary.csv")
BT = pd.read_csv(TABLES / "backtest_summary.csv")
COHORT = pd.read_csv(TABLES / "cohort_retention.csv", index_col=0)
MONTHLY = pd.read_csv(TABLES / "monthly_kpis.csv")


def test_cleaning_funnel_counts_add_up():
    q = METRICS["data_quality"]
    removed = (
        q["duplicates_removed"]
        + q["cancelled_invoice_rows_removed"]
        + q["nonpositive_quantity_rows_removed"]
        + q["nonpositive_price_rows_removed"]
    )
    assert q["raw_rows"] - removed == q["valid_sales_rows"]
    assert q["valid_sales_rows"] - q["missing_customer_rows"] == q["customer_sales_rows"]


def test_revenue_reconciles():
    q = METRICS["data_quality"]
    assert q["valid_sales_revenue_gbp"] == pytest.approx(q["customer_sales_revenue_gbp"] + q["missing_customer_revenue_gbp"], abs=0.05)
    active_12m = FEATURES["monetary_12m"].sum()
    assert active_12m == pytest.approx(METRICS["customer_base"]["active_revenue_12m_gbp"], abs=1.0)
    # The active base's trailing-12m revenue must be a subset of all identified revenue.
    assert active_12m < q["customer_sales_revenue_gbp"]


def test_active_and_lapsed_partition_customers():
    total = METRICS["customer_base"]["identified_customers_total"]
    active = METRICS["customer_base"]["active_customers_12m"]
    lapsed = METRICS["customer_base"]["lapsed_customers_gt_365d"]
    assert len(FEATURES) == active
    assert active + lapsed == total


def test_no_scored_customer_is_lapsed():
    assert (FEATURES["freq_12m"] > 0).all()
    assert (FEATURES["monetary_12m"] > 0).all()


def test_risk_score_is_bounded_and_tier_consistent():
    assert FEATURES["risk_score"].between(0, 85).all()
    assert FEATURES["risk_score"].equals(FEATURES["recency_points"] + FEATURES["decline_points"])
    assert set(FEATURES["risk_tier"]) <= {"High", "Medium", "Low"}
    assert (FEATURES.loc[FEATURES["risk_tier"] == "High", "risk_score"] >= 35).all()
    assert (FEATURES.loc[FEATURES["risk_tier"] == "Medium", "risk_score"].between(15, 34)).all()
    assert (FEATURES.loc[FEATURES["risk_tier"] == "Low", "risk_score"] < 15).all()


def test_revenue_at_risk_equals_high_tier_value():
    high = FEATURES.loc[FEATURES["risk_tier"] == "High", "monetary_12m"].sum()
    assert FEATURES["revenue_at_risk"].sum() == pytest.approx(high, abs=0.01)
    assert (FEATURES.loc[FEATURES["risk_tier"] != "High", "revenue_at_risk"] == 0).all()


def test_risk_summary_matches_features():
    grouped = FEATURES.groupby("risk_tier")["monetary_12m"].sum()
    for _, row in RISK.iterrows():
        assert row["revenue_12m"] == pytest.approx(grouped[row["risk_tier"]], abs=0.05)
    assert RISK["customers"].sum() == len(FEATURES)
    assert RISK["revenue_share_pct"].sum() == pytest.approx(100.0, abs=0.05)


def test_rfm_totals_match_active_base():
    assert RFM["customers"].sum() == len(FEATURES)
    assert RFM["revenue_12m"].sum() == pytest.approx(FEATURES["monetary_12m"].sum(), abs=0.05)
    assert RFM["revenue_share_pct"].sum() == pytest.approx(100.0, abs=0.05)


def test_monthly_trend_excludes_partial_december_2011():
    assert MONTHLY["month"].max() == "2011-11"
    assert MONTHLY["month"].min() == "2009-12"
    assert (MONTHLY["revenue"] > 0).all()


def test_backtest_orders_risk_tiers():
    b = BT.set_index("risk_tier")
    assert b.loc["High", "retention_rate_pct"] < b.loc["Medium", "retention_rate_pct"]
    assert b.loc["High", "retention_rate_pct"] < b.loc["Low", "retention_rate_pct"]
    assert b.loc["High", "avg_forward_revenue_90d"] < b.loc["Low", "avg_forward_revenue_90d"]
    assert b.loc["High", "retention_rate_pct"] == pytest.approx(39.8, abs=0.1)
    assert b.loc["Low", "retention_rate_pct"] == pytest.approx(69.2, abs=0.1)


def test_cohort_matrix_starts_at_100_and_masks_future():
    assert (COHORT["month_0"].round(6) == 100).all()
    # The last cohort (Nov 2011) cannot have observed month 1 yet.
    last = COHORT.index[-1]
    assert pd.isna(COHORT.loc[last, "month_1"])
    # Retention can never exceed 100%.
    values = COHORT.stack().dropna()
    assert (values <= 100.0001).all()
