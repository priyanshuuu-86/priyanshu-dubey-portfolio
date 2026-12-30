"""Figures + metrics.json from the saved backtest/forecast/inventory artifacts.

Called at the end of `train.py`, and runnable standalone to regenerate figures and metrics
without retraining:

    python src/finalize.py
"""
from __future__ import annotations

import json

import numpy as np
import pandas as pd

from config import (
    DATA_PROCESSED,
    DEFAULT_HOLDING_RATE_DAILY,
    DEFAULT_LEAD_TIME_DAYS,
    DEFAULT_MARGIN,
    DEFAULT_REVIEW_PERIOD_DAYS,
    DEFAULT_SERVICE_LEVEL,
    FIGURES,
    N_BACKTEST_FOLDS,
    OUTPUTS,
    TABLES,
)
from features import LGBM_FEATURES


def finalize(
    train: pd.DataFrame,
    test: pd.DataFrame,
    folds_df: pd.DataFrame,
    comp: pd.DataFrame,
    imp: pd.DataFrame,
    val_out: pd.DataFrame,
    inv_summary: dict,
    curve: pd.DataFrame,
    lt_df: pd.DataFrame,
    best_iter_final: int | None = None,
    n_final: int | None = None,
    inner_metric: dict | None = None,
) -> dict:
    from train import (  # imported lazily to avoid a circular import
        chart_backtest,
        chart_error_analysis,
        chart_feature_importance,
        chart_inventory,
        chart_model_comparison,
        chart_sales_overview,
        chart_seasonality,
        reg_metrics,
    )

    FIGURES.mkdir(parents=True, exist_ok=True)
    quality = json.loads((DATA_PROCESSED / "data_quality.json").read_text())
    test_out = pd.read_csv(TABLES / "test_forecast.csv", parse_dates=["Date"])
    ss = pd.read_csv(TABLES / "store_forecast_summary.csv")
    test_stores = set(test["Store"].unique())
    o = val_out.loc[(val_out["Open"] == 1) & (val_out["Sales"] > 0)].copy()

    # ---- figures ----
    print("\nDrawing figures ...", flush=True)
    chart_sales_overview(train, test)
    chart_seasonality(train)
    chart_backtest(val_out)
    chart_model_comparison(folds_df)
    chart_error_analysis(val_out)
    chart_feature_importance(imp)
    chart_inventory(curve, lt_df, DEFAULT_SERVICE_LEVEL)

    # ---- metrics.json ----
    f3 = folds_df.loc[folds_df["fold"] == N_BACKTEST_FOLDS].iloc[0]
    best_fold = folds_df.loc[folds_df["lgbm_rmspe"].idxmin()]
    worst_fold = folds_df.loc[folds_df["lgbm_rmspe"].idxmax()]
    o_test = o.loc[o["Store"].isin(test_stores)]
    o_naive = reg_metrics(o_test["Sales"].to_numpy(), o_test["Forecast_Naive"].to_numpy())
    o_ridge = reg_metrics(o_test["Sales"].to_numpy(), o_test["Forecast_Ridge"].to_numpy())
    o_lgbm = reg_metrics(o_test["Sales"].to_numpy(), o_test["Forecast"].to_numpy())

    t_open = test_out.loc[test_out["Open"] == 1]
    daily_open = train.loc[train["Open"] == 1].groupby("Date")["Sales"].mean()
    dec_peak = float(train.loc[(train["Open"] == 1) & (train["Month"] == 12) & (train["Day"].between(15, 24)), "Sales"].mean())
    non_dec = float(train.loc[(train["Open"] == 1) & (train["Month"] != 12), "Sales"].mean())
    promo_mean = float(train.loc[(train["Open"] == 1) & (train["Promo"] == 1), "Sales"].mean())
    nopromo_mean = float(train.loc[(train["Open"] == 1) & (train["Promo"] == 0), "Sales"].mean())

    metrics = {
        "dataset": {
            "name": "Rossmann Store Sales",
            "train_rows": quality["raw"]["train_rows"],
            "stores_train": quality["raw"]["train_stores"],
            "train_start": quality["raw"]["train_start"],
            "train_end": quality["raw"]["train_end"],
            "test_rows": quality["raw"]["test_rows"],
            "stores_test": quality["raw"]["test_stores"],
            "test_start": quality["raw"]["test_start"],
            "test_end": quality["raw"]["test_end"],
            "modelled_open_rows": quality["open_days"]["train_open_with_sales_rows"],
            "features": len(LGBM_FEATURES),
        },
        "data_quality": quality,
        "eda": {
            "mean_sales_open": round(float(daily_open.mean()), 1),
            "promo_mean": round(promo_mean, 1),
            "nonpromo_mean": round(nopromo_mean, 1),
            "promo_uplift_pct": round(100 * (promo_mean / nopromo_mean - 1), 1),
            "december_peak_mean": round(dec_peak, 1),
            "non_december_mean": round(non_dec, 1),
            "december_uplift_pct": round(100 * (dec_peak / non_dec - 1), 1),
            "sunday_open_stores": quality["open_days"]["stores_ever_open_sunday"],
        },
        "backtest": {
            "design": "3 rolling-origin folds × 42-day (6-week) forecast windows; each fold trains only on data before its window; early stopping uses an inner 6-week window inside the training history, then the model is refit on all history before the fold.",
            "validation_window": f"{f3['valid_start']} → {f3['valid_end']}",
            "folds": folds_df.to_dict(orient="records"),
            "models": comp.to_dict(orient="records"),
            "selected_model": "LightGBM (log1p target)",
            "lgbm_rmspe_mean": round(float(folds_df["lgbm_rmspe"].mean()), 4),
            "lgbm_rmspe_std": round(float(folds_df["lgbm_rmspe"].std(ddof=0)), 4),
            "lgbm_rmspe_fold3": float(f3["lgbm_rmspe"]),
            "lgbm_rmspe_fold3_test_stores": float(f3["lgbm_rmspe_test_stores"]),
            "ridge_rmspe_mean": round(float(folds_df["ridge_rmspe"].mean()), 4),
            "naive_rmspe_mean": round(float(folds_df["naive_rmspe"].mean()), 4),
            "lgbm_vs_naive_improvement_pct": round(100 * (1 - folds_df["lgbm_rmspe"].mean() / folds_df["naive_rmspe"].mean()), 1),
            "lgbm_vs_ridge_improvement_pct": round(100 * (1 - folds_df["lgbm_rmspe"].mean() / folds_df["ridge_rmspe"].mean()), 1),
            "fold3_lgbm_test_stores_rmspe": o_lgbm["rmspe"],
            "fold3_ridge_test_stores_rmspe": o_ridge["rmspe"],
            "fold3_naive_test_stores_rmspe": o_naive["rmspe"],
            "best_fold": int(best_fold["fold"]),
            "worst_fold": int(worst_fold["fold"]),
            "fold3_wmape": float(f3["lgbm_wmape"]),
            "fold3_mae": float(f3["lgbm_mae"]),
            "fold3_bias_pct": float(f3["lgbm_bias_pct"]),
        },
        "final_model": {
            "inner_best_iter": int(best_iter_final) if best_iter_final is not None else None,
            "trees": int(n_final) if n_final is not None else None,
            "inner_rmspe": float(inner_metric["rmspe"]) if inner_metric is not None else None,
            "trained_on_rows": int(((train["Open"] == 1) & (train["Sales"] > 0)).sum()),
            "top_features": [
                {"feature": r["feature"], "gain_share_pct": float(r["gain_share_pct"])}
                for _, r in imp.head(12).iterrows()
            ],
        },
        "test_forecast": {
            "rows": int(len(test_out)),
            "open_rows": int((test_out["Open"] == 1).sum()),
            "closed_rows": int((test_out["Open"] == 0).sum()),
            "total_forecast_sales": round(float(test_out["Forecast"].sum()), 0),
            "mean_forecast_open_day": round(float(t_open["Forecast"].mean()), 1),
            "mean_forecast_promo_day": round(float(t_open.loc[t_open["Promo"] == 1, "Forecast"].mean()), 1),
            "mean_forecast_nonpromo_day": round(float(t_open.loc[t_open["Promo"] == 0, "Forecast"].mean()), 1),
            "forecast_promo_uplift_pct": round(float(100 * (t_open.loc[t_open["Promo"] == 1, "Forecast"].mean() / t_open.loc[t_open["Promo"] == 0, "Forecast"].mean() - 1)), 1),
            "mean_expected_growth_pct": round(float(ss["expected_growth_pct"].mean()), 2),
            "median_expected_growth_pct": round(float(ss["expected_growth_pct"].median()), 2),
        },
        "inventory": {
            "defaults": {
                "service_level": DEFAULT_SERVICE_LEVEL,
                "lead_time_days": DEFAULT_LEAD_TIME_DAYS,
                "review_period_days": DEFAULT_REVIEW_PERIOD_DAYS,
                "holding_rate_daily_pct": round(100 * DEFAULT_HOLDING_RATE_DAILY, 3),
                "margin_pct": round(100 * DEFAULT_MARGIN, 1),
            },
            "default_summary": inv_summary,
            "curve": curve.round(3).to_dict(orient="records"),
            "leadtime": lt_df.round(3).to_dict(orient="records"),
        },
    }
    with open(OUTPUTS / "metrics.json", "w") as f:
        json.dump(metrics, f, indent=2)
    return metrics


def finalize_from_outputs() -> dict:
    """Rebuild figures + metrics.json from the committed CSV tables (no retraining)."""
    from simulate import simulate_inventory

    train = pd.read_parquet(DATA_PROCESSED / "train_base.parquet")
    test = pd.read_parquet(DATA_PROCESSED / "test_base.parquet")
    folds_df = pd.read_csv(TABLES / "backtest_folds.csv")
    comp = pd.read_csv(TABLES / "model_comparison.csv")
    imp = pd.read_csv(TABLES / "feature_importance.csv")
    val_out = pd.read_csv(TABLES / "validation_forecast.csv", parse_dates=["Date"])
    curve = pd.read_csv(TABLES / "inventory_curve.csv")
    lt_df = pd.read_csv(TABLES / "inventory_leadtime.csv")

    val_sim = val_out[["Store", "Date", "Open", "Sales", "Forecast"]].copy()
    inv_summary, _ = simulate_inventory(
        val_sim, service_level=DEFAULT_SERVICE_LEVEL, lead_time_days=DEFAULT_LEAD_TIME_DAYS,
        review_period_days=DEFAULT_REVIEW_PERIOD_DAYS, holding_rate_daily=DEFAULT_HOLDING_RATE_DAILY, margin=DEFAULT_MARGIN,
    )

    # Final-model metadata is written by train.py; these are the values from the reference run.
    meta_path = OUTPUTS / "final_model_meta.json"
    if meta_path.exists():
        meta = json.loads(meta_path.read_text())
    else:
        meta = {"inner_best_iter": 1853, "trees": 2038, "inner_rmspe": 0.1174}
    return finalize(
        train, test, folds_df, comp, imp, val_out, inv_summary, curve, lt_df,
        best_iter_final=int(meta["inner_best_iter"]), n_final=int(meta["trees"]),
        inner_metric={"rmspe": float(meta["inner_rmspe"])},
    )


if __name__ == "__main__":
    m = finalize_from_outputs()
    print("metrics.json and figures rebuilt from outputs.")
    print(json.dumps({k: m["backtest"][k] for k in ["lgbm_rmspe_mean", "lgbm_rmspe_fold3", "lgbm_vs_naive_improvement_pct"]}, indent=2))
