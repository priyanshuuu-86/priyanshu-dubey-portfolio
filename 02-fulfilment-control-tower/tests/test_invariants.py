"""Invariant tests for the Olist Fulfilment & CX Control Tower outputs.

Run from the project root after `python src/analysis.py`:
    pytest -q
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
TABLES = ROOT / "outputs" / "tables"
METRICS = json.loads((ROOT / "outputs" / "metrics.json").read_text())
MONTHLY = pd.read_csv(TABLES / "monthly_kpis.csv")
STATE = pd.read_csv(TABLES / "state_performance.csv")
CATEGORY = pd.read_csv(TABLES / "category_performance.csv")
SELLER = pd.read_csv(TABLES / "seller_scorecard.csv")
BUCKET = pd.read_csv(TABLES / "review_by_lateness.csv")
HANDOFF = pd.read_csv(TABLES / "handoff_effect.csv")
REPEAT = pd.read_csv(TABLES / "repeat_analysis.csv")


def test_etl_reconciles_orders_and_statuses():
    q = METRICS["data_quality"]
    assert sum(q["status_counts"].values()) == q["raw_rows"]["orders"]
    assert q["status_counts"]["delivered"] == q["delivered_orders"]
    assert q["review_coverage_pct"] == pytest.approx(99.2, abs=0.1)


def test_monthly_window_is_complete():
    assert MONTHLY["month"].iloc[0] == "2017-01"
    assert MONTHLY["month"].iloc[-1] == "2018-08"
    assert (MONTHLY["late_rate_pct"] >= 0).all() and (MONTHLY["late_rate_pct"] <= 100).all()
    assert (MONTHLY["orders"] >= MONTHLY["delivered_orders"]).all()


def test_weighted_monthly_late_rate_is_plausible():
    weighted = float((MONTHLY["late_rate_pct"] / 100 * MONTHLY["delivered_orders"]).sum() / MONTHLY["delivered_orders"].sum() * 100)
    assert 4.0 <= weighted <= 9.0
    assert METRICS["totals"]["delivered_orders"] >= int(MONTHLY["delivered_orders"].sum())


def test_bucket_orders_sum_to_delivered_and_reviews_bounded():
    assert BUCKET["orders"].sum() == METRICS["totals"]["delivered_orders"]
    assert BUCKET["share_of_orders_pct"].sum() == pytest.approx(100.0, abs=0.05)
    assert BUCKET["avg_review"].between(1, 5).all()
    assert BUCKET["one_star_share_pct"].between(0, 100).all()
    # Lateness steepens the damage: on-time reviews > 1-3d > 4-7d
    by = BUCKET.set_index("lateness_bucket")
    assert by.loc["On time / early", "avg_review"] > by.loc["1-3 days late", "avg_review"] > by.loc["4-7 days late", "avg_review"]


def test_handoff_effect_direction_and_shares():
    h = HANDOFF.set_index("handoff_status")
    assert h.loc["Handoff on time", "late_rate_pct"] < h.loc["Handoff after seller deadline", "late_rate_pct"]
    total = h["orders"].sum()
    assert total <= METRICS["totals"]["delivered_orders"]
    assert h["share_of_orders_pct"].sum() == pytest.approx(100.0, abs=0.05)
    assert METRICS["handoff"]["late_orders_with_late_handoff_share_pct"] == pytest.approx(27.8, abs=0.5)


def test_repeat_analysis_direction_and_censoring():
    r = REPEAT.set_index("first_order_delivery")
    assert set(r.index) == {"On time", "Late"}
    assert r.loc["On time", "repeat_rate_180d_pct"] > r.loc["Late", "repeat_rate_180d_pct"]
    assert r["customers"].sum() == METRICS["repeat"]["mature_first_orders"]
    assert (r["repeat_180"] <= r["customers"]).all()


def test_state_and_category_tables_are_sane():
    assert STATE["late_rate_pct"].between(0, 100).all()
    assert CATEGORY["late_rate_pct"].between(0, 100).all()
    assert CATEGORY["avg_review"].between(1, 5).all()
    assert (STATE["delivered_orders"] >= 50).all()
    assert (CATEGORY["delivered_orders"] >= 100).all()
    # SP is the largest state and has a lower late rate than RJ
    s = STATE.set_index("state")
    assert s.loc["SP", "delivered_orders"] > s.loc["RJ", "delivered_orders"]
    assert s.loc["SP", "late_rate_pct"] < s.loc["RJ", "late_rate_pct"]


def test_seller_scorecard_invariants():
    assert SELLER["orders"].sum() <= METRICS["totals"]["delivered_orders"]
    assert SELLER["late_rate_pct"].between(0, 100).all()
    assert (SELLER["late_orders"] <= SELLER["orders"]).all()
    assert SELLER["seller_id"].is_unique
    assert len(SELLER) == METRICS["sellers"]["sellers_total"]


def test_headline_metrics_consistency():
    ex = METRICS["experience"]
    assert ex["avg_review_on_time"] == pytest.approx(4.29, abs=0.01)
    assert ex["avg_review_late"] == pytest.approx(2.27, abs=0.01)
    assert ex["late_share_of_all_one_star_reviews_pct"] == pytest.approx(36.7, abs=0.2)
    assert ex["one_star_share_late_pct"] > 5 * ex["one_star_share_on_time_pct"]
