"""Rolling-origin backtest, final model, Kaggle-test forecast, inventory simulation, figures.

Run after etl.py:
    python src/etl.py
    python src/train.py     (~8-10 min on a 10-core laptop)

Outputs:
    outputs/metrics.json
    outputs/tables/{backtest_folds,model_comparison,error_by_dimension,feature_importance,
                    validation_forecast,test_forecast,store_forecast_summary,
                    inventory_curve,inventory_store_default}.csv
    outputs/figures/01..07_*.png
    models/model_lgbm.txt   (not committed — retrain to reproduce)
"""
from __future__ import annotations

import json
import time
import warnings

import lightgbm as lgb
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
import matplotlib.ticker as mtick
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from config import (
    DEFAULT_HOLDING_RATE_DAILY,
    DEFAULT_LEAD_TIME_DAYS,
    DEFAULT_MARGIN,
    DEFAULT_REVIEW_PERIOD_DAYS,
    DEFAULT_SERVICE_LEVEL,
    EARLY_STOPPING_ROUNDS,
    DATA_PROCESSED,
    FIGURES,
    LGBM_PARAMS,
    MODELS,
    N_BACKTEST_FOLDS,
    OUTPUTS,
    SERVICE_LEVEL_GRID,
    TABLES,
    TRAIN_END,
    VALIDATION_DAYS,
)
from features import (
    LGBM_CATEGORICAL,
    LGBM_FEATURES,
    RIDGE_CAT,
    RIDGE_FEATURES,
    RIDGE_NUM,
    add_store_profile,
    prepare_lgbm_frame,
    prepare_ridge_frame,
)
from simulate import service_level_curve, simulate_inventory
from eda import write_eda_tables
from finalize import finalize

warnings.filterwarnings("ignore")

# ---- Design system (shared with Projects 01–03) -------------------------
NAVY = "#12263A"
TEAL = "#0E7C86"
AQUA = "#5FB7B2"
AMBER = "#E9A23B"
CORAL = "#D95D39"
SLATE = "#64748B"
GRID = "#E2E8F0"
plt.rcParams.update({
    "figure.dpi": 150,
    "savefig.dpi": 180,
    "font.family": "DejaVu Sans",
    "axes.titlesize": 12.5,
    "axes.titleweight": "bold",
    "axes.titlecolor": NAVY,
    "axes.labelsize": 10,
    "axes.labelcolor": SLATE,
    "xtick.color": SLATE,
    "ytick.color": SLATE,
    "axes.edgecolor": "#D7DEE5",
    "axes.spines.top": False,
    "axes.spines.right": False,
    "figure.facecolor": "white",
    "axes.facecolor": "white",
    "savefig.facecolor": "white",
})


# =====================================================================
# Metrics
# =====================================================================
def reg_metrics(y: np.ndarray, p: np.ndarray) -> dict:
    y = np.asarray(y, dtype=float)
    p = np.asarray(p, dtype=float)
    mask = y > 0
    y, p = y[mask], p[mask]
    err = p - y
    return {
        "rmspe": round(float(np.sqrt(np.mean((err / y) ** 2))), 4),
        "wmape": round(float(np.sum(np.abs(err)) / np.sum(y)), 4),
        "mae": round(float(np.mean(np.abs(err))), 1),
        "rmse": round(float(np.sqrt(np.mean(err ** 2))), 1),
        "bias_pct": round(float(100 * np.mean(err / y)), 2),
        "n": int(len(y)),
    }


# =====================================================================
# Models
# =====================================================================
def fit_lgbm(X_tr, y_tr, X_es=None, y_es=None, n_estimators: int | None = None):
    params = dict(LGBM_PARAMS)
    if n_estimators is not None:
        params["n_estimators"] = int(n_estimators)
    model = lgb.LGBMRegressor(**params)
    if X_es is not None:
        model.fit(
            X_tr, np.log1p(y_tr), eval_set=[(X_es, np.log1p(y_es))], eval_metric="rmse",
            categorical_feature=LGBM_CATEGORICAL,
            callbacks=[lgb.early_stopping(EARLY_STOPPING_ROUNDS, verbose=False)],
        )
    else:
        model.fit(X_tr, np.log1p(y_tr), categorical_feature=LGBM_CATEGORICAL)
    return model


def build_ridge() -> Pipeline:
    pre = ColumnTransformer([
        ("num", Pipeline([("impute", SimpleImputer(strategy="median")), ("scale", StandardScaler())]), RIDGE_NUM),
        ("cat", Pipeline([
            ("impute", SimpleImputer(strategy="constant", fill_value="MISSING")),
            ("ohe", OneHotEncoder(handle_unknown="ignore", min_frequency=0.01, sparse_output=True)),
        ]), RIDGE_CAT),
    ])
    return Pipeline([("pre", pre), ("model", Ridge(alpha=1.0, solver="lsqr", max_iter=300))])


def predict_sales(model, X, is_log: bool = True) -> np.ndarray:
    p = model.predict(X)
    if is_log:
        p = np.expm1(p)
    return np.clip(p, 0, None)


# =====================================================================
# Figures
# =====================================================================
def chart_sales_overview(train: pd.DataFrame, test: pd.DataFrame):
    daily = train.loc[train["Open"] == 1].groupby("Date")["Sales"].mean()
    smooth = daily.rolling(28, min_periods=14).mean().dropna()
    fig, ax = plt.subplots(figsize=(12.2, 4.9))
    ax.plot(smooth.index, smooth.values, color=TEAL, lw=2.0)
    ax.axvspan(pd.Timestamp("2015-06-20"), pd.Timestamp("2015-07-31"), color=AMBER, alpha=0.28, lw=0,
               label="Backtest window (6 weeks)")
    ax.axvspan(pd.Timestamp("2015-08-01"), pd.Timestamp("2015-09-17"), color=CORAL, alpha=0.22, lw=0,
               label="Forecast horizon (test, 7 weeks)")
    ax.set_ylabel("Mean sales per open store (28-day average)")
    ax.xaxis.set_major_locator(mdates.MonthLocator(interval=3))
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%b %Y"))
    ax.grid(axis="y", color=GRID, lw=0.8)
    ax.set_axisbelow(True)
    ax.legend(frameon=False, fontsize=8.6, loc="lower left", ncol=2)
    # annotate December peak days (15–24 Dec) with the 28-day line
    for year in [2013, 2014]:
        peak_days = daily.loc[f"{year}-12-15":f"{year}-12-24"].mean()
        xy_date = smooth.loc[f"{year}-12-10":f"{year}-12-31"].idxmax()
        ax.annotate(f"Dec {year} peak days\n≈ {peak_days:,.0f}", xy=(xy_date, smooth.loc[xy_date]),
                    xytext=(pd.Timestamp(f"{year}-08-10"), ax.get_ylim()[1] * 1.11), fontsize=8.3, color=CORAL,
                    arrowprops=dict(arrowstyle="-", color=CORAL, lw=0.9))
    ax.set_ylim(ax.get_ylim()[0], ax.get_ylim()[1] * 1.17)
    ax.set_title("Sales are strongly seasonal — mid-December spikes and a summer dip — so the model must learn the calendar",
                 loc="left", pad=30)
    ax.text(0, 1.015, "Daily mean sales per open store, 28-day rolling average · 1,115 stores · Jan 2013 – Jul 2015 · shaded windows are the backtest and the Kaggle forecast period",
            transform=ax.transAxes, fontsize=8.8, color=SLATE)
    fig.tight_layout()
    fig.savefig(FIGURES / "01_sales_overview.png", bbox_inches="tight")
    plt.close(fig)


def chart_seasonality(train: pd.DataFrame):
    o = train.loc[(train["Open"] == 1) & (train["Sales"] > 0)]
    dow = o.groupby(["DayOfWeek", "Promo"])["Sales"].mean().unstack("Promo")
    month = o.groupby("Month")["Sales"].mean()
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.0, 4.4))
    x = np.arange(1, 8)
    w = 0.38
    ax1.bar(x - w / 2, dow.get(0).reindex(x).values, width=w, color=SLATE, label="No promo")
    ax1.bar(x + w / 2, dow.get(1).reindex(x).values, width=w, color=TEAL, label="Promo")
    ax1.set_xticks(x)
    ax1.set_xticklabels(["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"])
    ax1.set_ylabel("Mean sales per open store")
    ax1.set_title("Promo days sell ~39% more — Monday and Sunday are strongest", loc="left")
    ax1.legend(frameon=False, fontsize=8.4)
    ax1.grid(axis="y", color=GRID, lw=0.8)
    ax1.set_axisbelow(True)

    colors = [CORAL if m in (11, 12) else TEAL for m in month.index]
    bars = ax2.bar(month.index, month.values, color=colors, width=0.7)
    for b, v in zip(bars, month.values):
        ax2.text(b.get_x() + b.get_width() / 2, v + 60, f"{v/1000:.1f}k", ha="center", fontsize=7.4, color=NAVY)
    ax2.set_xticks(range(1, 13))
    ax2.set_xticklabels(["J", "F", "M", "A", "M", "J", "J", "A", "S", "O", "N", "D"])
    ax2.set_xlabel("Month")
    ax2.set_ylabel("Mean sales per open store")
    ax2.set_ylim(0, month.max() * 1.18)
    ax2.set_title("December runs ~25% above the rest of the year", loc="left")
    ax2.grid(axis="y", color=GRID, lw=0.8)
    ax2.set_axisbelow(True)

    fig.suptitle("Demand is driven by calendar and promotions — the two strongest, most predictable levers",
                 x=0.012, y=0.995, ha="left", fontsize=12.8, fontweight="bold", color=NAVY)
    fig.text(0.012, 0.905, "Open store-days with sales > 0 · 844,338 store-days · daily sales in dataset currency units",
             fontsize=9.0, color=SLATE)
    fig.tight_layout(rect=[0, 0, 1, 0.87])
    fig.savefig(FIGURES / "02_seasonality.png", bbox_inches="tight")
    plt.close(fig)


def chart_backtest(valid: pd.DataFrame):
    o = valid.loc[(valid["Open"] == 1) & (valid["Sales"] > 0)]
    daily = valid.loc[valid["Open"] == 1].groupby("Date").agg(actual=("Sales", "sum"), forecast=("Forecast", "sum"))
    di = daily.index
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.4, 4.4), gridspec_kw={"width_ratios": [1.5, 1]})
    ax1.plot(di, daily["actual"] / 1e6, color=TEAL, lw=2.2, label="Actual sales")
    ax1.plot(di, daily["forecast"] / 1e6, color=CORAL, lw=2.0, ls="--", label="LightGBM forecast")
    ax1.set_ylabel("Total open-store sales (millions)")
    ax1.xaxis.set_major_locator(mdates.WeekdayLocator(byweekday=mdates.MO, interval=1))
    ax1.xaxis.set_major_formatter(mdates.DateFormatter("%d %b"))
    ax1.set_title("Backtest — last 6 weeks of train (all stores)", loc="left")
    ax1.legend(frameon=False, fontsize=8.6, loc="lower left")
    ax1.grid(axis="y", color=GRID, lw=0.8)
    ax1.set_axisbelow(True)

    store_rmspe = o.groupby("Store").apply(lambda g: np.sqrt(np.mean(((g["Forecast"] - g["Sales"]) / g["Sales"]) ** 2)) * 100)
    ax2.hist(store_rmspe.clip(upper=40), bins=np.arange(0, 41, 2), color=AQUA, edgecolor="white")
    ax2.axvline(store_rmspe.median(), color=CORAL, ls="--", lw=1.5)
    ax2.text(store_rmspe.median() + 1.2, ax2.get_ylim()[1] * 0.88, f"Median {store_rmspe.median():.1f}%", color=CORAL, fontsize=8.6, fontweight="bold")
    ax2.set_xlabel("Store RMSPE (%)")
    ax2.set_ylabel("Number of stores")
    ax2.set_title("Store-level error", loc="left")
    ax2.grid(axis="y", color=GRID, lw=0.8)
    ax2.set_axisbelow(True)

    fig.suptitle("The forecast tracks the daily total closely — and most stores sit under 10% error",
                 x=0.012, y=0.995, ha="left", fontsize=12.8, fontweight="bold", color=NAVY)
    fig.text(0.012, 0.905, "Rolling-origin backtest · validation window 20 Jun – 31 Jul 2015 · 1,115 stores · forecast made with only data before 20 Jun",
             fontsize=9.0, color=SLATE)
    fig.tight_layout(rect=[0, 0, 1, 0.87])
    fig.savefig(FIGURES / "03_backtest_forecast.png", bbox_inches="tight")
    plt.close(fig)


def chart_model_comparison(folds_df: pd.DataFrame):
    fig, ax = plt.subplots(figsize=(8.6, 4.5))
    x = np.arange(len(folds_df))
    w = 0.26
    specs = [("naive_rmspe", "Naive (store mean × day-of-week)", SLATE),
             ("ridge_rmspe", "Ridge regression", AMBER),
             ("lgbm_rmspe", "LightGBM (log target)", TEAL)]
    for i, (col, name, color) in enumerate(specs):
        vals = folds_df[col].values * 100
        bars = ax.bar(x + (i - 1) * w, vals, width=w, color=color, label=name)
        for b, v in zip(bars, vals):
            ax.text(b.get_x() + b.get_width() / 2, v + 0.35, f"{v:.1f}%", ha="center", fontsize=8.2, color=NAVY)
    ax.set_xticks(x)
    ax.set_xticklabels([f"Fold {int(r['fold'])}\n{r['valid_start']} → {r['valid_end']}" for _, r in folds_df.iterrows()], fontsize=8.4)
    ax.set_ylabel("RMSPE (%) — lower is better")
    ax.set_ylim(0, folds_df[["naive_rmspe", "ridge_rmspe", "lgbm_rmspe"]].values.max() * 100 * 1.22)
    ax.yaxis.set_major_formatter(mtick.PercentFormatter())
    ax.legend(frameon=False, fontsize=8.6, loc="upper right")
    ax.grid(axis="y", color=GRID, lw=0.8)
    ax.set_axisbelow(True)
    ax.set_title("LightGBM beats the naive baseline on every fold — the calendar and promo signal is real", loc="left", pad=30)
    ax.text(0, 1.015, "Three rolling-origin backtests, each a 6-week window · RMSPE on open days with sales > 0 · lower is better",
            transform=ax.transAxes, fontsize=9.0, color=SLATE)
    fig.tight_layout()
    fig.savefig(FIGURES / "04_model_comparison.png", bbox_inches="tight")
    plt.close(fig)


def chart_error_analysis(valid: pd.DataFrame):
    o = valid.loc[(valid["Open"] == 1) & (valid["Sales"] > 0)].copy()
    o["ape"] = np.abs(o["Forecast"] - o["Sales"]) / o["Sales"]
    o["se"] = ((o["Forecast"] - o["Sales"]) / o["Sales"]) ** 2
    dow = o.groupby("DayOfWeek")["se"].mean().pipe(np.sqrt) * 100
    promo = o.groupby("Promo")["se"].mean().pipe(np.sqrt) * 100
    stype = o.groupby("StoreType")["se"].mean().pipe(np.sqrt) * 100

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.6, 4.2))
    ax1.bar(dow.index.astype(str), dow.values, color=[CORAL if v == dow.max() else TEAL for v in dow.values], width=0.66)
    for i, v in enumerate(dow.values):
        ax1.text(i + 1, v + 0.35, f"{v:.1f}%", ha="center", fontsize=8.1, color=NAVY)
    ax1.set_xticks(range(1, 8))
    ax1.set_xticklabels(["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"])
    ax1.set_ylabel("RMSPE (%)")
    ax1.set_ylim(0, dow.max() * 1.25)
    ax1.set_title("Weekends carry the highest error (Sunday: only 193 open store-days)", loc="left")
    ax1.grid(axis="y", color=GRID, lw=0.8)
    ax1.set_axisbelow(True)

    labels = ["No promo", "Promo", "Type a", "Type b", "Type c", "Type d"]
    vals = [promo.get(0, np.nan), promo.get(1, np.nan)] + [stype.get(s, np.nan) for s in ["a", "b", "c", "d"]]
    colors = [SLATE, TEAL] + [AQUA] * 4
    bars = ax2.bar(labels, vals, color=colors, width=0.66)
    for b, v in zip(bars, vals):
        ax2.text(b.get_x() + b.get_width() / 2, v + 0.3, f"{v:.1f}%", ha="center", fontsize=8.1, color=NAVY)
    ax2.set_ylabel("RMSPE (%)")
    ax2.set_ylim(0, np.nanmax(vals) * 1.3)
    ax2.set_title("Promo days (lower error) and store types", loc="left")
    ax2.tick_params(axis="x", labelsize=8.2)
    ax2.grid(axis="y", color=GRID, lw=0.8)
    ax2.set_axisbelow(True)

    fig.suptitle("Where the model makes mistakes: weekend days and store types a and c — promo days are actually easier",
                 x=0.012, y=0.995, ha="left", fontsize=12.4, fontweight="bold", color=NAVY)
    fig.text(0.012, 0.905, "Rolling-origin backtest · validation window 20 Jun – 31 Jul 2015 · RMSPE on open days with sales > 0",
             fontsize=9.0, color=SLATE)
    fig.tight_layout(rect=[0, 0, 1, 0.87])
    fig.savefig(FIGURES / "05_error_analysis.png", bbox_inches="tight")
    plt.close(fig)


def chart_feature_importance(imp: pd.DataFrame):
    top = imp.head(15).sort_values("gain_share_pct")
    pretty = {
        "STORE_LOG_SALES_MEAN": "Store mean sales (log)",
        "STORE_LOG_SALES_STD": "Store sales volatility",
        "STORE_SALES_MEDIAN": "Store median sales",
        "STORE_CUSTOMERS_MEAN": "Store mean customers",
        "STORE_SALES_PER_CUSTOMER": "Sales per customer",
        "STORE_PROMO_UPLIFT": "Store promo uplift (log)",
        "STORE_RECENT_LOG_DIFF": "Last 90d vs store history",
        "STORE_OPEN_RATIO": "Store open ratio",
        "STORE_DOW1_LOGDIFF": "Store Mon vs its average",
        "STORE_DOW2_LOGDIFF": "Store Tue vs its average",
        "STORE_DOW3_LOGDIFF": "Store Wed vs its average",
        "STORE_DOW4_LOGDIFF": "Store Thu vs its average",
        "STORE_DOW5_LOGDIFF": "Store Fri vs its average",
        "STORE_DOW6_LOGDIFF": "Store Sat vs its average",
        "STORE_DOW7_LOGDIFF": "Store Sun vs its average",
        "Promo": "Promo (today)",
        "DayOfWeek": "Day of week",
        "Month": "Month",
        "Day": "Day of month",
        "Year": "Year",
        "WeekOfYear": "Week of year",
        "DayOfYear": "Day of year",
        "IsMonthStart": "Start of month",
        "IsMonthEnd": "End of month",
        "IsQuarterEnd": "End of quarter",
        "SchoolHoliday": "School holiday",
        "StateHoliday": "State holiday",
        "StoreType": "Store type",
        "Assortment": "Assortment",
        "CompetitionDistance": "Distance to competitor",
        "CompetitionOpenMonths": "Competitor open (months)",
        "HasCompetitionInfo": "Has competitor info",
        "Promo2": "Promo2 programme",
        "Promo2OpenMonths": "Promo2 tenure (months)",
        "Promo2Running": "Promo2 running",
        "IsPromo2Month": "Promo2 active month",
    }
    labels = [pretty.get(f, f.replace("_", " ").title()) for f in top["feature"]]
    fig, ax = plt.subplots(figsize=(9.4, 5.8))
    bars = ax.barh(labels, top["gain_share_pct"], color=TEAL, height=0.68)
    for b, v in zip(bars, top["gain_share_pct"]):
        ax.text(b.get_width() + top["gain_share_pct"].max() * 0.012, b.get_y() + b.get_height() / 2, f"{v:.1f}%", va="center", fontsize=8.2, color=NAVY)
    ax.set_xlim(0, top["gain_share_pct"].max() * 1.18)
    ax.set_xlabel("Share of total LightGBM gain (%)")
    ax.set_title("What drives the forecast: store level, promo, day of week and the calendar", loc="left", pad=30)
    ax.text(0, 1.015, "Final LightGBM model trained on all open store-days (Jan 2013 – Jul 2015) · gain importance, % of total",
            transform=ax.transAxes, fontsize=9.0, color=SLATE)
    ax.grid(axis="x", color=GRID, lw=0.8)
    ax.set_axisbelow(True)
    fig.tight_layout()
    fig.savefig(FIGURES / "06_feature_importance.png", bbox_inches="tight")
    plt.close(fig)


def chart_inventory(curve: pd.DataFrame, lt_df: pd.DataFrame, default_sl: float):
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.8, 4.4))
    x = curve["service_level_target_pct"]
    ax1.plot(x, curve["holding_cost_pct_of_demand"], color=TEAL, lw=2.3, marker="o", ms=4.5, label="Holding cost")
    ax1.plot(x, curve["lost_margin_pct_of_demand"], color=CORAL, lw=2.3, marker="o", ms=4.5, label="Lost margin (stockouts)")
    ax1.plot(x, curve["total_cost_pct_of_demand"], color=NAVY, lw=2.4, ls="--", label="Total cost")
    ax1.axvline(default_sl * 100, color=SLATE, ls=":", lw=1.1)
    ax1.text(default_sl * 100 + 0.25, ax1.get_ylim()[1] * 0.93, f"Default {default_sl*100:.0f}%", fontsize=8.4, color=SLATE)
    ax1.set_xlabel("Cycle service level target (%)")
    ax1.set_ylabel("Cost as % of demand value")
    ax1.yaxis.set_major_formatter(mtick.PercentFormatter())
    ax1.set_title("Service level is cheap at store level …", loc="left")
    ax1.legend(frameon=False, fontsize=8.2, loc="center left")
    ax1.grid(color=GRID, lw=0.8)
    ax1.set_axisbelow(True)

    for sl, color, marker in [(90, SLATE, "o"), (95, TEAL, "o"), (99, CORAL, "s")]:
        d = lt_df.loc[np.isclose(lt_df["service_level_target_pct"], sl)].sort_values("lead_time_days")
        ax2.plot(d["lead_time_days"], d["avg_inventory_days"], color=color, lw=2.2, marker=marker, ms=4.5, label=f"Inventory days · {sl}% service")
    ax2.axvline(DEFAULT_LEAD_TIME_DAYS, color=SLATE, ls=":", lw=1.1)
    ax2.set_xlabel("Supplier lead time (days)")
    ax2.set_ylabel("Average inventory (days of supply)")
    ax2.set_title("…but lead time is the real inventory driver", loc="left")
    ax2.legend(frameon=False, fontsize=8.0, loc="upper left")
    ax2.grid(color=GRID, lw=0.8)
    ax2.set_axisbelow(True)

    fig.suptitle("Inventory simulator: with an accurate forecast, service is cheap — lead time is what ties up cash",
                 x=0.012, y=0.995, ha="left", fontsize=12.6, fontweight="bold", color=NAVY)
    fig.text(0.012, 0.905,
             f"Validation window 20 Jun – 31 Jul 2015 · all stores · review every {DEFAULT_REVIEW_PERIOD_DAYS}d · "
             f"holding 0.05%/day · margin {DEFAULT_MARGIN*100:.0f}% · right chart at three service-level targets",
             fontsize=8.8, color=SLATE)
    fig.tight_layout(rect=[0, 0, 1, 0.87])
    fig.savefig(FIGURES / "07_inventory_tradeoff.png", bbox_inches="tight")
    plt.close(fig)


# =====================================================================
# Main
# =====================================================================
def main():
    t0 = time.time()
    FIGURES.mkdir(parents=True, exist_ok=True)
    TABLES.mkdir(parents=True, exist_ok=True)
    MODELS.mkdir(parents=True, exist_ok=True)

    quality = json.loads((DATA_PROCESSED / "data_quality.json").read_text())
    write_eda_tables()
    train = pd.read_parquet(DATA_PROCESSED / "train_base.parquet")
    test = pd.read_parquet(DATA_PROCESSED / "test_base.parquet")
    train = train.sort_values(["Date", "Store"]).reset_index(drop=True)
    test_stores = set(test["Store"].unique())
    print(f"Train {train.shape} · Test {test.shape} · test stores {len(test_stores)}", flush=True)

    end = pd.Timestamp(TRAIN_END)
    folds = []
    for k in range(N_BACKTEST_FOLDS, 0, -1):
        v_end = end - pd.Timedelta(days=VALIDATION_DAYS * (N_BACKTEST_FOLDS - k))
        v_start = v_end - pd.Timedelta(days=VALIDATION_DAYS - 1)
        folds.append({"fold": k, "valid_start": v_start, "valid_end": v_end})

    fold_rows = []
    valid3: pd.DataFrame | None = None
    oof_rows = []

    for f in folds:
        k, v_start, v_end = f["fold"], f["valid_start"], f["valid_end"]
        t_fold = time.time()
        hist = train.loc[train["Date"] < v_start]
        valid_all = train.loc[(train["Date"] >= v_start) & (train["Date"] <= v_end)].copy()
        print(f"\n--- Fold {k}: validate {v_start.date()} .. {v_end.date()} | history {len(hist):,} rows", flush=True)

        tr_df = add_store_profile(hist.loc[(hist["Open"] == 1) & (hist["Sales"] > 0)], hist)
        va_all = add_store_profile(valid_all, hist)
        open_mask = (va_all["Open"] == 1)
        va_open = va_all.loc[open_mask].copy()

        # ---- inner early-stopping window (last 6 weeks inside the fold's training history) ----
        inner_end = v_start - pd.Timedelta(days=1)
        inner_start = inner_end - pd.Timedelta(days=VALIDATION_DAYS - 1)
        hist_inner = hist.loc[hist["Date"] < inner_start]
        tr_inner = add_store_profile(hist_inner.loc[(hist_inner["Open"] == 1) & (hist_inner["Sales"] > 0)], hist_inner)
        va_inner = add_store_profile(
            hist.loc[(hist["Date"] >= inner_start) & (hist["Date"] <= inner_end) & (hist["Open"] == 1) & (hist["Sales"] > 0)],
            hist_inner,
        )
        es_model = fit_lgbm(prepare_lgbm_frame(tr_inner), tr_inner["Sales"].to_numpy(),
                            prepare_lgbm_frame(va_inner), va_inner["Sales"].to_numpy())
        best_iter = int(es_model.best_iteration_ or LGBM_PARAMS["n_estimators"])
        n_refit = int(round(best_iter * 1.1))
        print(f"  inner early stop: best_iter={best_iter} → refit trees={n_refit}", flush=True)

        model = fit_lgbm(prepare_lgbm_frame(tr_df), tr_df["Sales"].to_numpy(), n_estimators=n_refit)
        pred = predict_sales(model, prepare_lgbm_frame(va_open))
        va_open["Forecast"] = pred
        print(f"  LightGBM backtest done in {time.time() - t_fold:.0f}s", flush=True)

        # ---- baselines ----
        dow_cols = np.column_stack([va_open[f"STORE_DOW{d}_LOGDIFF"].to_numpy() for d in range(1, 8)])
        naive = np.expm1(va_open["STORE_LOG_SALES_MEAN"].to_numpy()
                         + dow_cols[np.arange(len(va_open)), va_open["DayOfWeek"].to_numpy() - 1])
        va_open["Forecast_Naive"] = np.clip(naive, 0, None)

        ridge = build_ridge()
        ridge.fit(prepare_ridge_frame(tr_df), np.log1p(tr_df["Sales"].to_numpy()))
        va_open["Forecast_Ridge"] = predict_sales(ridge, prepare_ridge_frame(va_open))
        print(f"  Ridge done in {time.time() - t_fold:.0f}s total", flush=True)

        # ---- metrics ----
        y = va_open["Sales"].to_numpy()
        m_lg = reg_metrics(y, va_open["Forecast"].to_numpy())
        m_ridge = reg_metrics(y, va_open["Forecast_Ridge"].to_numpy())
        m_naive = reg_metrics(y, va_open["Forecast_Naive"].to_numpy())
        tstore = va_open["Store"].isin(test_stores).to_numpy()
        m_lg_ts = reg_metrics(y[tstore], va_open["Forecast"].to_numpy()[tstore])

        fold_rows.append({
            "fold": k, "valid_start": str(v_start.date()), "valid_end": str(v_end.date()),
            "history_rows": int(len(hist)), "train_rows": int(len(tr_df)), "valid_open_rows": int(open_mask.sum()),
            "inner_best_iter": best_iter, "refit_trees": n_refit,
            "lgbm_rmspe": m_lg["rmspe"], "ridge_rmspe": m_ridge["rmspe"], "naive_rmspe": m_naive["rmspe"],
            "lgbm_wmape": m_lg["wmape"], "lgbm_mae": m_lg["mae"], "lgbm_bias_pct": m_lg["bias_pct"],
            "ridge_wmape": m_ridge["wmape"], "naive_wmape": m_naive["wmape"],
            "lgbm_rmspe_test_stores": m_lg_ts["rmspe"],
        })
        print(f"  RMSPE  LightGBM {m_lg['rmspe']:.4f} | Ridge {m_ridge['rmspe']:.4f} | Naive {m_naive['rmspe']:.4f} | LGBM test-stores {m_lg_ts['rmspe']:.4f}", flush=True)

        # keep full fold-3 predictions (open + closed days) for dashboard + simulator
        if k == N_BACKTEST_FOLDS:
            closed = va_all.loc[~open_mask].copy()
            for c in ["Forecast", "Forecast_Ridge", "Forecast_Naive"]:
                closed[c] = 0.0
            valid3 = pd.concat([va_open, closed], ignore_index=True).sort_values(["Date", "Store"])
            # store-level daily model error for the simulator (open days)
            oof_rows.append(va_open[["Store", "Date", "Sales", "Forecast"]].assign(fold=k))

    folds_df = pd.DataFrame(fold_rows).sort_values("fold").reset_index(drop=True)
    folds_df.to_csv(TABLES / "backtest_folds.csv", index=False)

    # ---- model comparison table ----
    comp = pd.DataFrame([
        {
            "model": "Naive baseline (store mean × day-of-week)",
            "rmspe_mean": folds_df["naive_rmspe"].mean(), "rmspe_std": folds_df["naive_rmspe"].std(ddof=0),
            "wmape_mean": folds_df["naive_wmape"].mean(),
            **{f"rmspe_fold{k}": folds_df.loc[folds_df["fold"] == k, "naive_rmspe"].iloc[0] for k in [1, 2, 3]},
        },
        {
            "model": "Ridge regression (log target)",
            "rmspe_mean": folds_df["ridge_rmspe"].mean(), "rmspe_std": folds_df["ridge_rmspe"].std(ddof=0),
            "wmape_mean": folds_df["ridge_wmape"].mean(),
            **{f"rmspe_fold{k}": folds_df.loc[folds_df["fold"] == k, "ridge_rmspe"].iloc[0] for k in [1, 2, 3]},
        },
        {
            "model": "LightGBM (log target) — selected",
            "rmspe_mean": folds_df["lgbm_rmspe"].mean(), "rmspe_std": folds_df["lgbm_rmspe"].std(ddof=0),
            "wmape_mean": folds_df["lgbm_wmape"].mean(),
            **{f"rmspe_fold{k}": folds_df.loc[folds_df["fold"] == k, "lgbm_rmspe"].iloc[0] for k in [1, 2, 3]},
        },
    ])
    comp = comp.round(4)
    comp.to_csv(TABLES / "model_comparison.csv", index=False)
    print("\n" + comp.to_string(index=False), flush=True)

    # ---- final model: early-stop on last 6 weeks, refit on everything, forecast the test set ----
    print("\n--- Final model", flush=True)
    final_inner_end = end
    final_inner_start = end - pd.Timedelta(days=VALIDATION_DAYS - 1)   # 2015-06-20 .. 2015-07-31
    hist_inner = train.loc[train["Date"] < final_inner_start]
    tr_inner = add_store_profile(hist_inner.loc[(hist_inner["Open"] == 1) & (hist_inner["Sales"] > 0)], hist_inner)
    va_inner = add_store_profile(
        train.loc[(train["Date"] >= final_inner_start) & (train["Open"] == 1) & (train["Sales"] > 0)], hist_inner
    )
    es_final = fit_lgbm(prepare_lgbm_frame(tr_inner), tr_inner["Sales"].to_numpy(),
                        prepare_lgbm_frame(va_inner), va_inner["Sales"].to_numpy())
    best_iter_final = int(es_final.best_iteration_ or LGBM_PARAMS["n_estimators"])
    n_final = int(round(best_iter_final * 1.1))
    inner_metric = reg_metrics(va_inner["Sales"].to_numpy(), predict_sales(es_final, prepare_lgbm_frame(va_inner)))
    print(f"  inner early stop (20 Jun–31 Jul 2015): best_iter={best_iter_final} → final trees={n_final}, inner RMSPE {inner_metric['rmspe']:.4f}", flush=True)

    full_df = add_store_profile(train.loc[(train["Open"] == 1) & (train["Sales"] > 0)], train)
    final_model = fit_lgbm(prepare_lgbm_frame(full_df), full_df["Sales"].to_numpy(), n_estimators=n_final)
    final_model.booster_.save_model(str(MODELS / "model_lgbm.txt"))
    print("  final model trained; forecasting test ...", flush=True)

    test_feat = add_store_profile(test.copy(), train)
    pred_test = predict_sales(final_model, prepare_lgbm_frame(test_feat))
    test_feat["Forecast"] = np.where(test_feat["Open"] == 1, pred_test, 0.0)
    test_out = test_feat[["Id", "Store", "Date", "DayOfWeek", "Open", "Promo", "StateHoliday", "SchoolHoliday", "Forecast"]].copy()
    test_out["Forecast"] = test_out["Forecast"].round(1)
    test_out.to_csv(TABLES / "test_forecast.csv", index=False)

    # ---- feature importance ----
    gain = final_model.booster_.feature_importance(importance_type="gain")
    splits = final_model.booster_.feature_importance(importance_type="split")
    imp = pd.DataFrame({"feature": LGBM_FEATURES, "gain": gain, "splits": splits})
    imp["gain_share_pct"] = (100 * imp["gain"] / imp["gain"].sum()).round(2)
    imp = imp.sort_values("gain", ascending=False).reset_index(drop=True)
    imp.to_csv(TABLES / "feature_importance.csv", index=False)

    # ---- validation table (fold 3) + error analysis ----
    val_out = valid3[[
        "Store", "Date", "DayOfWeek", "Month", "Open", "Promo", "StateHoliday", "SchoolHoliday",
        "StoreType", "Assortment", "Sales", "Forecast", "Forecast_Ridge", "Forecast_Naive",
    ]].copy()
    for c in ["Sales", "Forecast", "Forecast_Ridge", "Forecast_Naive"]:
        val_out[c] = val_out[c].round(1)
    val_out["Date"] = val_out["Date"].dt.strftime("%Y-%m-%d")
    val_out.to_csv(TABLES / "validation_forecast.csv", index=False)

    o = val_out.loc[(val_out["Open"] == 1) & (val_out["Sales"] > 0)].copy()
    o["se"] = ((o["Forecast"] - o["Sales"]) / o["Sales"]) ** 2
    o["ape_pct"] = 100 * np.abs(o["Forecast"] - o["Sales"]) / o["Sales"]
    err_rows = []
    for dim in ["DayOfWeek", "Promo", "StoreType", "Assortment", "Month"]:
        g = o.groupby(dim)["se"].agg(["mean", "size"]).reset_index()
        g["dimension"] = dim
        g["segment"] = g[dim].astype(str)
        g["rmspe_pct"] = (100 * np.sqrt(g["mean"])).round(2)
        g["median_ape_pct"] = o.groupby(dim)["ape_pct"].median().values
        g["bias_pct"] = (100 * o.groupby(dim).apply(lambda x: np.mean((x["Forecast"] - x["Sales"]) / x["Sales"]))).values
        err_rows.append(g[["dimension", "segment", "size", "rmspe_pct", "median_ape_pct", "bias_pct"]])
    err_df = pd.concat(err_rows, ignore_index=True).round(2)
    err_df.to_csv(TABLES / "error_by_dimension.csv", index=False)

    # per-store backtest metrics for fold 3
    store_metrics = o.groupby("Store").apply(lambda g: pd.Series({
        "valid_sales": g["Sales"].sum(),
        "valid_forecast": g["Forecast"].sum(),
        "store_rmspe_pct": 100 * np.sqrt(np.mean(((g["Forecast"] - g["Sales"]) / g["Sales"]) ** 2)),
        "store_bias_pct": 100 * np.mean((g["Forecast"] - g["Sales"]) / g["Sales"]),
    })).reset_index()

    # ---- test-period store summary + recent actuals for the dashboard ----
    last42_start = end - pd.Timedelta(days=VALIDATION_DAYS - 1)
    recent_actual = (
        train.loc[(train["Date"] >= last42_start) & (train["Open"] == 1)]
        .groupby("Store")
        .agg(recent_sales=("Sales", "sum"), recent_open_days=("Open", "size"))
    )
    t_open = test_out.loc[test_out["Open"] == 1]
    test_store = t_open.groupby("Store").agg(
        forecast_sales=("Forecast", "sum"), forecast_open_days=("Forecast", "size"),
        forecast_promo_days=("Promo", "sum"),
    )
    test_store["forecast_mean_per_open_day"] = test_store["forecast_sales"] / test_store["forecast_open_days"]
    test_store["forecast_promo_mean"] = t_open.loc[t_open["Promo"] == 1].groupby("Store")["Forecast"].mean()
    test_store["forecast_nonpromo_mean"] = t_open.loc[t_open["Promo"] == 0].groupby("Store")["Forecast"].mean()
    store_test_total = test_out.groupby("Store").agg(
        forecast_total_all_days=("Forecast", "sum"), open_days=("Open", "sum"), promo_days=("Promo", "sum"),
    )
    ss = store_test_total.join(test_store[["forecast_mean_per_open_day", "forecast_promo_mean", "forecast_nonpromo_mean"]])
    ss = ss.join(recent_actual)
    ss["recent_mean_per_open_day"] = ss["recent_sales"] / ss["recent_open_days"]
    ss["expected_growth_pct"] = 100 * (ss["forecast_mean_per_open_day"] / ss["recent_mean_per_open_day"] - 1)
    meta = train.groupby("Store").agg(
        StoreType=("StoreType", "first"), Assortment=("Assortment", "first"),
        CompetitionDistance=("CompetitionDistance", "first"), Promo2=("Promo2", "first"),
    )
    ss = ss.reset_index().merge(store_metrics, on="Store", how="left").merge(meta.reset_index(), on="Store", how="left")
    ss = ss.round(2)
    ss.to_csv(TABLES / "store_forecast_summary.csv", index=False)

    # small per-store daily history for the dashboard store chart (last 84 days of train)
    hist_since = end - pd.Timedelta(days=83)
    recent_hist = train.loc[train["Date"] >= hist_since, ["Store", "Date", "DayOfWeek", "Open", "Promo", "Sales"]].copy()
    recent_hist["Date"] = recent_hist["Date"].dt.strftime("%Y-%m-%d")
    recent_hist.to_csv(TABLES / "store_daily_recent.csv", index=False)

    # ---- inventory simulation on the fold-3 backtest (all stores) ----
    print("\n--- Inventory simulation", flush=True)
    val_sim = val_out[["Store", "Date", "Open", "Sales", "Forecast"]].copy()
    val_sim["Date"] = pd.to_datetime(val_sim["Date"])
    inv_summary, inv_stores = simulate_inventory(
        val_sim, service_level=DEFAULT_SERVICE_LEVEL, lead_time_days=DEFAULT_LEAD_TIME_DAYS,
        review_period_days=DEFAULT_REVIEW_PERIOD_DAYS, holding_rate_daily=DEFAULT_HOLDING_RATE_DAILY, margin=DEFAULT_MARGIN,
    )
    inv_stores.round(2).to_csv(TABLES / "inventory_store_default.csv", index=False)
    curve = service_level_curve(
        val_sim, SERVICE_LEVEL_GRID, lead_time_days=DEFAULT_LEAD_TIME_DAYS, review_period_days=DEFAULT_REVIEW_PERIOD_DAYS,
        holding_rate_daily=DEFAULT_HOLDING_RATE_DAILY, margin=DEFAULT_MARGIN,
    )
    curve.to_csv(TABLES / "inventory_curve.csv", index=False)
    lt_rows = []
    for lt in [1, 2, 4, 7, 10, 14]:
        for slv in [0.90, 0.95, 0.99]:
            s_lt, _ = simulate_inventory(
                val_sim, service_level=slv, lead_time_days=lt, review_period_days=DEFAULT_REVIEW_PERIOD_DAYS,
                holding_rate_daily=DEFAULT_HOLDING_RATE_DAILY, margin=DEFAULT_MARGIN,
            )
            lt_rows.append({
                "lead_time_days": lt, "service_level_target_pct": round(100 * slv, 1),
                "fill_rate_pct": s_lt["fill_rate_pct"], "stockout_days_pct": s_lt["stockout_days_pct"],
                "avg_inventory_days": round(s_lt["avg_inventory_days"], 2),
                "holding_cost_pct_of_demand": s_lt["holding_cost_pct_of_demand"],
                "lost_margin_pct_of_demand": s_lt["lost_margin_pct_of_demand"],
                "total_cost_pct_of_demand": s_lt["total_cost_pct_of_demand"],
            })
    lt_df = pd.DataFrame(lt_rows)
    lt_df.to_csv(TABLES / "inventory_leadtime.csv", index=False)
    print(pd.DataFrame([inv_summary]).T.to_string(), flush=True)
    print(curve.to_string(index=False), flush=True)
    print(lt_df.to_string(index=False), flush=True)

    # ---- persist final-model metadata, then figures + metrics.json ----
    final_meta = {
        "inner_best_iter": int(best_iter_final),
        "trees": int(n_final),
        "inner_rmspe": float(inner_metric["rmspe"]),
        "trained_on_rows": int(len(full_df)),
    }
    (OUTPUTS / "final_model_meta.json").write_text(json.dumps(final_meta, indent=2))

    metrics = finalize(
        train=train, test=test, folds_df=folds_df, comp=comp, imp=imp, val_out=val_out,
        inv_summary=inv_summary, curve=curve, lt_df=lt_df,
        best_iter_final=best_iter_final, n_final=n_final, inner_metric=inner_metric,
    )

    print(f"\nDone in {time.time() - t0:.0f}s")
    print(json.dumps({k: metrics["backtest"][k] for k in ["lgbm_rmspe_mean", "lgbm_rmspe_std", "lgbm_rmspe_fold3", "lgbm_rmspe_fold3_test_stores", "ridge_rmspe_mean", "naive_rmspe_mean", "lgbm_vs_naive_improvement_pct", "lgbm_vs_ridge_improvement_pct"]}, indent=2))


if __name__ == "__main__":
    main()
