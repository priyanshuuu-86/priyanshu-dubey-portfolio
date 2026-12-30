"""Invariant tests for the Credit Risk Lab outputs.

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
SHAP_META = json.loads((OUT / "shap_meta.json").read_text())
QUALITY = json.loads((ROOT / "data" / "processed" / "data_quality.json").read_text())

COMP = pd.read_csv(TABLES / "model_comparison.csv")
FOLDS = pd.read_csv(TABLES / "cv_folds.csv")
BANDS = pd.read_csv(TABLES / "risk_bands.csv")
DEC = pd.read_csv(TABLES / "decision_curve.csv")
HOLDOUT = pd.read_csv(TABLES / "holdout_pd.csv")
SEG = pd.read_csv(TABLES / "segment_default_rates.csv")
SHAP_IMP = pd.read_csv(TABLES / "shap_importance.csv")
EXPLAIN = pd.read_csv(TABLES / "app_explain_sample.csv")
FI = pd.read_csv(TABLES / "feature_importance.csv")


def test_etl_reconciles_rows_and_features():
    assert QUALITY["raw_rows"] == 307_511
    assert QUALITY["final_rows"] == 307_511
    assert QUALITY["defaults"] == 24_825
    assert QUALITY["target_default_rate_pct"] == pytest.approx(8.07, abs=0.01)
    assert METRICS["dataset"]["features"] == 171
    assert QUALITY["bureau"]["rows"] == 1_716_428
    assert QUALITY["previous_application"]["rows"] == 1_670_214


def test_holdout_is_stratified_and_sized():
    assert METRICS["dataset"]["train_rows"] == 246_008
    assert METRICS["dataset"]["holdout_rows"] == 61_503
    assert len(HOLDOUT) == 61_503
    assert HOLDOUT["SK_ID_CURR"].is_unique
    assert METRICS["dataset"]["holdout_default_rate_pct"] == pytest.approx(8.07, abs=0.01)
    assert HOLDOUT["TARGET"].mean() * 100 == pytest.approx(8.07, abs=0.05)
    assert HOLDOUT["pd_calibrated"].between(0, 1).all()


def test_cv_folds_reconcile_with_training_set():
    assert len(FOLDS) == 5
    assert FOLDS["valid_rows"].sum() == METRICS["dataset"]["train_rows"]
    assert (FOLDS["best_iteration"] > 0).all()
    assert FOLDS["valid_auc"].std(ddof=0) < 0.01
    assert FOLDS["valid_auc"].mean() == pytest.approx(METRICS["models"]["cv_auc_mean"], abs=1e-4)


def test_model_comparison_direction():
    comp = COMP.set_index("model")
    lr_auc = comp.loc["Logistic regression baseline", "holdout_auc"]
    lgbm_auc = comp.loc["LightGBM (raw)", "holdout_auc"]
    cal_auc = comp.loc["LightGBM (isotonic-calibrated)", "holdout_auc"]
    assert 0.5 < lr_auc < lgbm_auc < 1.0
    assert cal_auc == pytest.approx(lgbm_auc, abs=0.005)
    assert comp.loc["LightGBM (raw)", "holdout_pr_auc"] > comp.loc["Logistic regression baseline", "holdout_pr_auc"]
    assert comp.loc["LightGBM (raw)", "holdout_ks"] > comp.loc["Logistic regression baseline", "holdout_ks"]
    assert METRICS["models"]["cv_auc_mean"] == pytest.approx(lgbm_auc, abs=0.01)


def test_calibration_is_honest():
    cal = METRICS["calibration"]
    assert cal["mean_predicted_pd_calibrated_pct"] == pytest.approx(cal["actual_default_rate_holdout_pct"], abs=0.3)
    assert cal["mean_abs_calibration_error_calibrated_pct"] < 2.0
    assert abs(cal["brier_calibrated"] - cal["brier_raw"]) < 0.001
    assert HOLDOUT["pd_calibrated"].mean() * 100 == pytest.approx(8.07, abs=0.2)


def test_risk_bands_are_monotone_and_reconcile():
    assert BANDS["applicants"].sum() == len(HOLDOUT)
    assert BANDS["share_of_applicants_pct"].sum() == pytest.approx(100.0, abs=0.05)
    assert BANDS["share_of_defaults_captured_pct"].sum() == pytest.approx(100.0, abs=0.05)
    assert BANDS["actual_default_rate_pct"].is_monotonic_increasing
    assert BANDS["avg_predicted_pd_pct"].is_monotonic_increasing
    # Calibration holds inside every band (predicted vs actual within ~1.5 pp)
    assert (BANDS["actual_default_rate_pct"] - BANDS["avg_predicted_pd_pct"]).abs().max() < 1.5
    assert BANDS["actual_default_rate_pct"].iloc[-1] > 35.0
    assert BANDS["actual_default_rate_pct"].iloc[0] < 4.0
    # Risk concentration: D+E carry a disproportionate share of defaults
    de = BANDS[BANDS["risk_band"].str.startswith(("D", "E"))]
    assert de["share_of_applicants_pct"].sum() < 20
    assert de["share_of_defaults_captured_pct"].sum() > 40


def test_score_formula_and_cutoffs():
    sc = METRICS["scorecard"]
    factor = sc["pdo"] / np.log(2)
    p = HOLDOUT["pd_calibrated"].clip(1e-6, 1 - 1e-6)
    expected = sc["base_score"] - factor * np.log((p / (1 - p)) / (1 / sc["base_odds_good_to_bad"]))
    assert np.allclose(HOLDOUT["score"], expected, atol=0.2)
    assert sc["score_cutoff_at_12pct_pd"] > sc["score_cutoff_at_30pct_pd"]  # safer PD = higher score
    assert 530 < sc["score_cutoff_at_12pct_pd"] < 560
    assert 495 < sc["score_cutoff_at_30pct_pd"] < 525


def test_decision_curve_matches_scoped_metrics():
    dec = DEC.set_index("threshold")
    row = dec.loc[0.12]
    at12 = METRICS["decision_defaults"]["at_12pct"]
    assert row["approval_rate_pct"] == pytest.approx(at12["approval_rate_pct"], abs=0.01)
    assert row["bad_rate_approved_pct"] == pytest.approx(at12["bad_rate_approved_pct"], abs=0.01)
    assert row["expected_profit_per_1000"] == pytest.approx(at12["expected_profit_per_1000"], abs=0.01)
    assert (DEC["approval_rate_pct"].between(0, 100)).all()
    assert DEC["approval_rate_pct"].is_monotonic_increasing
    # Profit peaks at the break-even PD (~16.7%)
    peak = DEC.loc[DEC["expected_profit_per_1000"].idxmax(), "threshold"]
    assert peak == pytest.approx(METRICS["decision_defaults"]["breakeven_pd_pct"] / 100, abs=0.03)
    # Expected and realised profit are close at the default cut-off (calibration holds)
    assert row["expected_profit_per_1000"] == pytest.approx(row["realized_profit_per_1000"], rel=0.05)
    # Approving everyone earns less than the 12% policy
    assert row["expected_profit_per_1000"] > dec.loc[0.50, "expected_profit_per_1000"]


def test_shap_outputs():
    assert SHAP_META["n_rows"] == len(EXPLAIN) == 3000
    assert SHAP_META["base_value_logodds"] < 0
    assert SHAP_IMP["feature"].iloc[0] == "EXT_SOURCE_MEAN"
    assert SHAP_IMP["share_pct"].sum() == pytest.approx(100.0, abs=0.6)
    assert SHAP_IMP["mean_abs_shap"].is_monotonic_decreasing
    assert SHAP_IMP["feature"].iloc[0] == "EXT_SOURCE_MEAN"
    assert len(SHAP_META["top_features"]) == 12
    for f in SHAP_META["top_features"]:
        assert f"fv_{f}" in EXPLAIN.columns and f"sv_{f}" in EXPLAIN.columns
    assert EXPLAIN["TARGET"].mean() == pytest.approx(HOLDOUT["TARGET"].mean(), abs=0.02)
    assert FI["gain"].is_monotonic_decreasing
    assert len(FI) == 171


def test_segment_default_direction():
    age = SEG[SEG["dimension"] == "AGE_BAND"].set_index("segment_value")["default_rate_pct"]
    ext = SEG[SEG["dimension"] == "EXT_SOURCE_BAND"].set_index("segment_value")["default_rate_pct"]
    assert age["<26"] > age["60+"]
    assert ext["Lowest 20%"] > ext["Highest 20%"]
    assert ext["Lowest 20%"] > 15 and ext["Highest 20%"] < 5
