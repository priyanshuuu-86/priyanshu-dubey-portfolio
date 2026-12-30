"""Interactive dashboard — Demand Forecasting & Inventory Simulator (Rossmann).

Run from the project folder:
    streamlit run dashboard/app.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from simulate import service_level_curve, simulate_inventory  # noqa: E402

TABLES = ROOT / "outputs" / "tables"
METRICS_PATH = ROOT / "outputs" / "metrics.json"

NAVY = "#12263A"
TEAL = "#0E7C86"
AQUA = "#5FB7B2"
CORAL = "#D95D39"
AMBER = "#E9A23B"
SLATE = "#64748B"
GRID = "#E2E8F0"
DOW_LABELS = {1: "Mon", 2: "Tue", 3: "Wed", 4: "Thu", 5: "Fri", 6: "Sat", 7: "Sun"}

st.set_page_config(
    page_title="Demand & Inventory Lab | Priyanshu Dubey",
    page_icon="📈",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown(
    """
<style>
    .stApp { background: #F6F8FB; }
    section[data-testid="stSidebar"] { background: #FFFFFF; border-right: 1px solid #E2E8F0; }
    .block-container { padding-top: 2rem; padding-bottom: 3rem; max-width: 1320px; }
    h1, h2, h3, h4 { color: #12263A !important; letter-spacing: -0.02em; }
    p, li, label { color: #334155; }
    .hero-title { font-size: 2.15rem; line-height: 1.12; font-weight: 800; color: #12263A; margin-bottom: .35rem; letter-spacing: -0.03em; }
    .hero-sub { font-size: 1.0rem; color: #64748B; max-width: 960px; margin-bottom: 1.25rem; line-height: 1.55; }
    .kpi-grid { display: grid; grid-template-columns: repeat(4, minmax(0, 1fr)); gap: 14px; margin: 6px 0 20px 0; }
    .kpi-card { background: #FFFFFF; border: 1px solid #E2E8F0; border-radius: 16px; padding: 16px 18px; box-shadow: 0 3px 14px rgba(18, 38, 58, 0.045); min-height: 108px; }
    .kpi-label { font-size: .72rem; text-transform: uppercase; letter-spacing: .08em; color: #64748B; font-weight: 700; margin-bottom: 5px; }
    .kpi-value { font-size: 1.75rem; font-weight: 800; color: #12263A; line-height: 1.15; }
    .kpi-note { font-size: .79rem; color: #0E7C86; margin-top: 5px; font-weight: 500; }
    .kpi-danger .kpi-value { color: #D95D39; }
    .kpi-danger .kpi-note { color: #B4462A; }
    .insight-box { background: #FFFFFF; border: 1px solid #E2E8F0; border-left: 4px solid #0E7C86; border-radius: 12px; padding: 14px 16px; margin-bottom: 10px; color: #334155; font-size: .92rem; line-height: 1.55; }
    .insight-box b { color: #12263A; }
    .warn-box { border-left-color: #D95D39; }
    .method-card { background: #FFFFFF; border: 1px solid #E2E8F0; border-radius: 14px; padding: 16px 18px; margin-bottom: 12px; color: #334155; font-size: .92rem; line-height: 1.6; }
    .pill { display: inline-block; padding: 4px 10px; border-radius: 999px; font-size: .75rem; font-weight: 700; margin-right: 6px; margin-bottom: 6px; }
    .pill-teal { background: #E6F4F4; color: #0E7C86; }
    .pill-coral { background: #FBEAE4; color: #B4462A; }
    .pill-amber { background: #FDF1DC; color: #9A6410; }
    @media (max-width: 900px) { .kpi-grid { grid-template-columns: repeat(2, minmax(0, 1fr)); } }
</style>
""",
    unsafe_allow_html=True,
)


@st.cache_data
def load_data() -> dict:
    with open(METRICS_PATH) as f:
        metrics = json.load(f)
    val = pd.read_csv(TABLES / "validation_forecast.csv", parse_dates=["Date"])
    test = pd.read_csv(TABLES / "test_forecast.csv", parse_dates=["Date"])
    return {
        "metrics": metrics,
        "daily": pd.read_csv(TABLES / "eda_daily.csv", parse_dates=["Date"]),
        "dow": pd.read_csv(TABLES / "eda_day_of_week.csv"),
        "month": pd.read_csv(TABLES / "eda_month.csv"),
        "events": pd.read_csv(TABLES / "eda_events.csv"),
        "stores": pd.read_csv(TABLES / "eda_store_summary.csv"),
        "val": val,
        "test": test,
        "summary": pd.read_csv(TABLES / "store_forecast_summary.csv"),
        "recent": pd.read_csv(TABLES / "store_daily_recent.csv", parse_dates=["Date"]),
        "folds": pd.read_csv(TABLES / "backtest_folds.csv"),
        "comparison": pd.read_csv(TABLES / "model_comparison.csv"),
        "errors": pd.read_csv(TABLES / "error_by_dimension.csv"),
        "importance": pd.read_csv(TABLES / "feature_importance.csv"),
        "curve": pd.read_csv(TABLES / "inventory_curve.csv"),
        "leadtime": pd.read_csv(TABLES / "inventory_leadtime.csv"),
        "inv_default": pd.read_csv(TABLES / "inventory_store_default.csv"),
    }


D = load_data()
M = D["metrics"]
BT = M["backtest"]
INV = M["inventory"]
INV_DEFAULT = INV["default_summary"]
INV_DEFAULTS = INV["defaults"]


def kpi(col, label_txt: str, value: str, note: str = "", danger: bool = False):
    cls = "kpi-card kpi-danger" if danger else "kpi-card"
    col.markdown(
        f'<div class="{cls}"><div class="kpi-label">{label_txt}</div>'
        f'<div class="kpi-value">{value}</div>'
        f'<div class="kpi-note">{note}</div></div>',
        unsafe_allow_html=True,
    )


def insight(text: str, danger: bool = False):
    st.markdown(f'<div class="insight-box {"warn-box" if danger else ""}">{text}</div>', unsafe_allow_html=True)


PLOT_LAYOUT = dict(
    paper_bgcolor="rgba(0,0,0,0)",
    plot_bgcolor="rgba(0,0,0,0)",
    font=dict(family="system-ui, -apple-system, Segoe UI, sans-serif", color=SLATE, size=12),
    margin=dict(l=10, r=10, t=46, b=10),
    hoverlabel=dict(bgcolor="white", font_size=12, font_family="system-ui"),
    legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="left", x=0),
)

PRETTY_FEATURES = {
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
    "StateHoliday": "State holiday", "StoreType": "Store type", "Assortment": "Assortment",
    "Promo": "Promo (today)", "SchoolHoliday": "School holiday", "DayOfWeek": "Day of week",
    "Month": "Month", "Day": "Day of month", "Year": "Year", "WeekOfYear": "Week of year",
    "DayOfYear": "Day of year", "IsMonthStart": "Start of month", "IsMonthEnd": "End of month",
    "IsQuarterEnd": "End of quarter", "CompetitionDistance": "Distance to competitor",
    "CompetitionOpenMonths": "Competitor open (months)", "HasCompetitionInfo": "Has competitor info",
    "Promo2": "Promo2 programme", "Promo2OpenMonths": "Promo2 tenure (months)",
    "Promo2Running": "Promo2 running", "IsPromo2Month": "Promo2 active month",
}


# =====================================================================
# Sidebar
# =====================================================================
with st.sidebar:
    st.markdown("## 📈 Demand & Inventory Lab")
    st.caption("Project 04 · Data Scientist portfolio")
    st.markdown(
        '<span class="pill pill-teal">LightGBM</span>'
        '<span class="pill pill-amber">Time-series CV</span>'
        '<span class="pill pill-coral">Inventory</span>',
        unsafe_allow_html=True,
    )
    st.markdown("---")
    page = st.radio(
        "Navigate",
        ["Overview", "Demand & Seasonality", "Model & Backtest", "Store Forecast", "Inventory Simulator", "Methodology"],
        label_visibility="collapsed",
    )
    st.markdown("---")
    st.markdown(
        f"**Dataset**  \nRossmann Store Sales  \n\n"
        f"**Stores**  \n{M['dataset']['stores_train']:,}  \n\n"
        f"**Store-days**  \n{M['dataset']['modelled_open_rows']:,} open  \n\n"
        f"**Backtest RMSPE**  \n{BT['lgbm_rmspe_mean']*100:.1f}% (3 folds)  \n\n"
        f"**Forecast horizon**  \n1 Aug – 17 Sep 2015"
    )
    st.caption("Built by Priyanshu Dubey · Data Analyst / Data Scientist")


# =====================================================================
# Page 1 — Overview
# =====================================================================
if page == "Overview":
    st.markdown('<div class="hero-title">Demand Forecasting & Inventory Simulator</div>', unsafe_allow_html=True)
    st.markdown(
        '<div class="hero-sub">A retailer lives or dies on two questions: how much will each store sell next week, and how much '
        'stock should sit behind that forecast? This project forecasts daily sales for 1,115 Rossmann stores six weeks ahead '
        'with a rolling-origin backtest, then turns the forecast into a replenishment policy you can tune.</div>',
        unsafe_allow_html=True,
    )

    eda, tf = M["eda"], M["test_forecast"]
    cols = st.columns(4)
    kpi(cols[0], "Backtest RMSPE", f"{BT['lgbm_rmspe_mean']*100:.1f}%",
        f"3 rolling 6-week folds · ±{BT['lgbm_rmspe_std']*100:.2f} pp · WMAPE {BT['fold3_wmape']*100:.1f}%")
    kpi(cols[1], "Beat the naive baseline by", f"{BT['lgbm_vs_naive_improvement_pct']:.0f}%",
        f"vs {BT['naive_rmspe_mean']*100:.1f}% naive · {BT['ridge_rmspe_mean']*100:.1f}% Ridge · 3 rolling folds")
    kpi(cols[2], "Promo uplift", f"+{eda['promo_uplift_pct']:.0f}%",
        f"Mid-December peak days +{eda['december_uplift_pct']:.0f}% vs rest of year — the calendar is the biggest lever")
    kpi(cols[3], "Inventory at 95% service", f"{INV_DEFAULT['fill_rate_pct']:.1f}% fill",
        f"{INV_DEFAULT['avg_inventory_days']:.1f} inventory days · holding {INV_DEFAULT['holding_cost_pct_of_demand']:.2f}% + lost margin {INV_DEFAULT['lost_margin_pct_of_demand']:.2f}% of demand", danger=True)

    daily = D["daily"].copy()
    daily["smooth"] = daily["mean_sales_open"].rolling(28, min_periods=14).mean()
    st.markdown("#### Two and a half years of daily demand")
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=daily["Date"], y=daily["smooth"], mode="lines", name="Mean sales per open store (28-day avg)",
                             line=dict(color=TEAL, width=2.4), hovertemplate="%{x|%d %b %Y}<br>%{y:,.0f}<extra></extra>"))
    fig.add_vrect(x0="2015-06-20", x1="2015-07-31", fillcolor=AMBER, opacity=0.22, line_width=0,
                  annotation_text="Backtest", annotation_position="top left", annotation_font_size=10, annotation_yshift=18)
    fig.add_vrect(x0="2015-08-01", x1="2015-09-17", fillcolor=CORAL, opacity=0.18, line_width=0,
                  annotation_text="Forecast", annotation_position="top left", annotation_font_size=10)
    fig.update_layout(**PLOT_LAYOUT, height=380, showlegend=False,
                      xaxis=dict(gridcolor=GRID, title=""),
                      yaxis=dict(title="Mean daily sales per open store", gridcolor=GRID, zeroline=False))
    st.plotly_chart(fig, width="stretch")
    st.caption("1,115 stores · Jan 2013 – Jul 2015 · December spikes are ~25% above the rest of the year; July–August is the summer dip the model must get right.")

    st.markdown("#### What this project proves")
    c1, c2, c3 = st.columns(3)
    with c1:
        insight(f"<b>1 · Forecasts are accurate and honest.</b> Three rolling-origin backtests: RMSPE <b>{BT['lgbm_rmspe_mean']*100:.1f}%</b> (5-fold style time CV, not a random split). Each fold is trained only on data "
                f"<i>before</i> its 6-week window, with early stopping on an inner window inside the training history. "
                f"On the 856 test stores, fold-3 RMSPE is <b>{BT['lgbm_rmspe_fold3_test_stores']*100:.1f}%</b>.")
    with c2:
        insight(f"<b>2 · The model learned the retail calendar.</b> Promo days sell <b>+{eda['promo_uplift_pct']:.0f}%</b> more, mid-December peak days "
                f"<b>+{eda['december_uplift_pct']:.0f}%</b> (the December month averages +26%), Mondays are the strongest day and Saturdays the weakest. "
                f"LightGBM beats a naive store-mean×day-of-week baseline by "
                f"<b>{BT['lgbm_vs_naive_improvement_pct']:.0f}%</b> and Ridge by <b>{BT['lgbm_vs_ridge_improvement_pct']:.0f}%</b>.")
    with c3:
        insight(f"<b>3 · Forecasts become stock decisions.</b> At a 95% service-level target with a 7-day lead time and weekly ordering, "
                f"the simulated policy meets <b>{INV_DEFAULT['fill_rate_pct']:.1f}%</b> of demand with <b>{INV_DEFAULT['avg_inventory_days']:.1f} days</b> of inventory — "
                f"total holding + stockout cost is only <b>{INV_DEFAULT['total_cost_pct_of_demand']:.2f}%</b> of demand. With an accurate forecast, service is cheap; "
                "lead time is the real inventory lever (14 days → 7.2 days of stock vs 4.1 at 2 days).", danger=True)

    st.markdown("##### How to use this dashboard")
    st.markdown(
        """
        - **Demand & Seasonality** — day-of-week, promo, month and store-type patterns behind the forecast.
        - **Model & Backtest** — how LightGBM compares with Ridge and the naive baseline across three rolling 6-week windows, plus error analysis and feature importance.
        - **Store Forecast** — pick any store and see last 12 weeks of actuals, the backtest forecast and the 7-week forward forecast.
        - **Inventory Simulator** — change service level, lead time, review period, holding cost and margin; see fill rate, inventory days and the cost of stockouts live.
        - **Methodology** — data, feature engineering, validation design, formulas, assumptions and limitations.
        """
    )


# =====================================================================
# Page 2 — Demand & Seasonality
# =====================================================================
elif page == "Demand & Seasonality":
    st.markdown("## Demand & Seasonality")
    st.markdown(
        '<div class="hero-sub">Before any model, understand what moves demand. Three patterns dominate: promotions, the day of the week, '
        'and the December holiday season — followed by a summer dip the forecast must respect.</div>',
        unsafe_allow_html=True,
    )

    dow = D["dow"]
    month = D["month"]
    c1, c2 = st.columns(2)
    with c1:
        st.markdown("##### Day of week × promotion")
        fig = go.Figure()
        for promo, color, name in [(0, SLATE, "No promo"), (1, TEAL, "Promo")]:
            d = dow.loc[dow["Promo"] == promo].sort_values("DayOfWeek")
            fig.add_trace(go.Bar(
                x=[DOW_LABELS[int(v)] for v in d["DayOfWeek"]], y=d["mean_sales"], name=name, marker_color=color,
                text=[f"{v:,.0f}" for v in d["mean_sales"]], textposition="outside",
                hovertemplate="%{x} · " + name + "<br>Ø %{y:,.0f}<extra></extra>",
            ))
        fig.update_layout(**PLOT_LAYOUT, height=380, barmode="group",
                          xaxis=dict(showgrid=False),
                          yaxis=dict(title="Mean sales per open store", gridcolor=GRID, zeroline=False))
        st.plotly_chart(fig, width="stretch")
        st.caption("Sunday has few open stores (only 33 stores ever open on Sunday) — treat its average with care.")
    with c2:
        st.markdown("##### Month of year")
        fig = go.Figure(go.Bar(
            x=["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"],
            y=month["mean_sales"],
            marker_color=[CORAL if m in (11, 12) else TEAL for m in month["Month"]],
            text=[f"{v:,.0f}" for v in month["mean_sales"]], textposition="outside",
            hovertemplate="%{x}<br>Ø %{y:,.0f}<extra></extra>",
        ))
        fig.update_layout(**PLOT_LAYOUT, height=380, showlegend=False,
                          xaxis=dict(showgrid=False),
                          yaxis=dict(title="Mean sales per open store", gridcolor=GRID, zeroline=False,
                                     range=[0, month["mean_sales"].max() * 1.2]))
        st.plotly_chart(fig, width="stretch")
        st.caption("December runs ~25% above the average month; July–August and September are the summer trough.")

    m = M["eda"]
    c1, c2, c3 = st.columns(3)
    with c1:
        insight(f"<b>Promo uplift is large and stable.</b> Open promo days average <b>{m['promo_mean']:,.0f}</b> vs <b>{m['nonpromo_mean']:,.0f}</b> without a promo — "
                f"<b>+{m['promo_uplift_pct']:.1f}%</b>. Promo is also the most controllable lever: the model sees the promo flag for future days, so it can forecast promo weeks directly.")
    with c2:
        insight(f"<b>December is the peak.</b> Mid-December days average <b>{m['december_peak_mean']:,.0f}</b> vs <b>{m['non_december_mean']:,.0f}</b> in other months (+{m['december_uplift_pct']:.1f}%). "
                "Calendar features — month, week, day-of-year — are what let a tree model anticipate it without any target lags.")
    with c3:
        insight("<b>Why no lags?</b> A 7-week-ahead forecast cannot use yesterday's sales because it does not exist yet at prediction time. "
                "The model uses only information known in advance — calendar, promo, holidays, store metadata and each store's history summary.", danger=True)

    st.markdown("#### Holiday effects")
    ev = D["events"].copy()
    ev["label"] = ev["dimension"] + " · " + ev["segment"]
    st.dataframe(
        ev[["dimension", "segment", "mean_sales", "n"]].rename(columns={"dimension": "Event", "segment": "Value", "mean_sales": "Mean sales", "n": "Store-days"}),
        hide_index=True, width="stretch",
    )
    st.caption("State holiday: 0 = none, a = public holiday, b = Easter, c = Christmas. Almost all stores are closed on public holidays, so only open store-days appear here.")

    st.markdown("#### Store profile")
    stores = D["stores"].copy()
    st_type = st.selectbox("Filter by store type", ["All", "a", "b", "c", "d"], index=0)
    tab1, tab2 = st.tabs(["Highest average sales", "Lowest average sales"])
    for tab, asc, n in [(tab1, False, 12), (tab2, True, 12)]:
        with tab:
            s = stores if st_type == "All" else stores.loc[stores["StoreType"] == st_type]
            s = s.sort_values("mean_sales_open", ascending=asc).head(n)
            st.dataframe(
                s[["Store", "StoreType", "Assortment", "mean_sales_open", "open_days", "promo_share_pct", "CompetitionDistance"]]
                .rename(columns={"StoreType": "Type", "mean_sales_open": "Mean sales (open days)", "open_days": "Open days",
                                 "promo_share_pct": "Promo days (%)", "CompetitionDistance": "Competitor distance (m)"})
                .style.format({"Mean sales (open days)": "{:,.0f}", "Open days": "{:,.0f}", "Promo days (%)": "{:.0f}%",
                               "Competitor distance (m)": "{:,.0f}", "Store": "{:.0f}"}, na_rep="—"),
                hide_index=True, width="stretch",
            )
    st.caption("Store-level averages over Jan 2013 – Jul 2015 on open days with sales > 0. Store type b (17 stores) has the highest average sales; type a is the most common.")


# =====================================================================
# Page 3 — Model & Backtest
# =====================================================================
elif page == "Model & Backtest":
    st.markdown("## Model & Backtest")
    st.markdown(
        '<div class="hero-sub">Time-series forecasts must be validated the way they will be used: train on the past, predict the future, '
        'never the other way around. Three rolling-origin folds of six weeks each, stepping back from the end of the training period.</div>',
        unsafe_allow_html=True,
    )

    cols = st.columns(4)
    kpi(cols[0], "LightGBM RMSPE (3 folds)", f"{BT['lgbm_rmspe_mean']*100:.2f}%", f"std ±{BT['lgbm_rmspe_std']*100:.2f} pp · WMAPE {BT['fold3_wmape']*100:.1f}%")
    kpi(cols[1], "Fold 3 (most recent)", f"{BT['lgbm_rmspe_fold3']*100:.2f}%", f"20 Jun – 31 Jul 2015 · 1,115 stores · bias {BT['fold3_bias_pct']:+.1f}%")
    kpi(cols[2], "Test-store subset (856)", f"{BT['lgbm_rmspe_fold3_test_stores']*100:.2f}%", "same fold, only the stores Kaggle asks us to forecast")
    kpi(cols[3], "Improvement vs baselines", f"−{BT['lgbm_vs_naive_improvement_pct']:.0f}% / −{BT['lgbm_vs_ridge_improvement_pct']:.0f}%",
        f"vs Naive {BT['naive_rmspe_mean']*100:.1f}% and Ridge {BT['ridge_rmspe_mean']*100:.1f}%", danger=True)

    st.markdown("#### Model comparison across the three rolling folds")
    comp = D["comparison"].copy()
    comp = comp.rename(columns={
        "model": "Model", "rmspe_mean": "RMSPE mean", "rmspe_std": "RMSPE std", "wmape_mean": "WMAPE mean",
        "rmspe_fold1": "Fold 1", "rmspe_fold2": "Fold 2", "rmspe_fold3": "Fold 3",
    })
    st.dataframe(comp.style.format({"RMSPE mean": "{:.4f}", "RMSPE std": "{:.4f}", "WMAPE mean": "{:.4f}", "Fold 1": "{:.4f}", "Fold 2": "{:.4f}", "Fold 3": "{:.4f}"}),
                 hide_index=True, width="stretch")
    st.caption("RMSPE = sqrt(mean(((forecast − actual)/actual)²)) on open days with sales > 0 — the Kaggle Rossmann metric. "
               "Naive = store geometric-mean sales × store day-of-week ratio. Ridge = linear model on the same features with one-hot categoricals. "
               "LightGBM = gradient-boosted trees on log1p(Sales).")

    folds = D["folds"].rename(columns={
        "fold": "Fold", "valid_start": "Window start", "valid_end": "Window end", "history_rows": "History rows",
        "train_rows": "Train rows", "valid_open_rows": "Valid open rows", "inner_best_iter": "Inner best iter",
        "refit_trees": "Refit trees", "lgbm_rmspe": "LGBM RMSPE", "ridge_rmspe": "Ridge RMSPE",
        "naive_rmspe": "Naive RMSPE", "lgbm_wmape": "LGBM WMAPE", "lgbm_mae": "LGBM MAE", "lgbm_bias_pct": "LGBM bias (%)",
        "ridge_wmape": "Ridge WMAPE", "naive_wmape": "Naive WMAPE", "lgbm_rmspe_test_stores": "LGBM RMSPE (test stores)",
    })
    st.markdown("##### Fold-by-fold detail")
    st.dataframe(folds.style.format({
        "History rows": "{:,.0f}", "Train rows": "{:,.0f}", "Valid open rows": "{:,.0f}",
        "LGBM RMSPE": "{:.4f}", "Ridge RMSPE": "{:.4f}", "Naive RMSPE": "{:.4f}", "LGBM WMAPE": "{:.4f}",
        "LGBM MAE": "{:,.0f}", "LGBM bias (%)": "{:+.2f}", "Ridge WMAPE": "{:.4f}", "Naive WMAPE": "{:.4f}",
        "LGBM RMSPE (test stores)": "{:.4f}",
    }), hide_index=True, width="stretch")
    st.caption("Each fold: (1) early-stop LightGBM on an inner 6-week window carved from the end of that fold's training history, "
               "(2) refit on the full pre-window history with the chosen number of trees, (3) predict the 6-week window. The evaluation window is never used for early stopping.")

    st.markdown("#### The backtest window: actual vs forecast")
    val = D["val"].copy()
    open_val = val.loc[val["Open"] == 1].copy()
    daily = open_val.groupby("Date").agg(actual=("Sales", "sum"), forecast=("Forecast", "sum"))
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=daily.index, y=daily["actual"], mode="lines", name="Actual", line=dict(color=NAVY, width=2.2)))
    fig.add_trace(go.Scatter(x=daily.index, y=daily["forecast"], mode="lines", name="LightGBM forecast", line=dict(color=CORAL, width=2.2, dash="dash")))
    fig.update_layout(**PLOT_LAYOUT, height=360, xaxis=dict(title="", gridcolor=GRID),
                      yaxis=dict(title="Total sales, all open stores", gridcolor=GRID, zeroline=False))
    st.plotly_chart(fig, width="stretch")
    st.caption("All 1,115 stores, 20 Jun – 31 Jul 2015. Sum of daily sales across open stores; the shape matches the actual closely.")

    c1, c2 = st.columns(2)
    with c1:
        st.markdown("##### One store: actual vs forecast")
        store_pick = st.selectbox("Store", sorted(open_val["Store"].unique().tolist()), index=0, key="bt_store")
        g = open_val.loc[open_val["Store"] == store_pick].sort_values("Date")
        fig = go.Figure()
        fig.add_trace(go.Scatter(x=g["Date"], y=g["Sales"], mode="lines+markers", name="Actual", line=dict(color=NAVY, width=2), marker=dict(size=4)))
        fig.add_trace(go.Scatter(x=g["Date"], y=g["Forecast"], mode="lines+markers", name="Forecast", line=dict(color=CORAL, width=2, dash="dash"), marker=dict(size=4)))
        fig.update_layout(**PLOT_LAYOUT, height=340, xaxis=dict(title="", gridcolor=GRID),
                          yaxis=dict(title="Daily sales", gridcolor=GRID, zeroline=False))
        st.plotly_chart(fig, width="stretch")
    with c2:
        st.markdown("##### Error by dimension")
        errs = D["errors"]
        dim = st.selectbox("Dimension", ["DayOfWeek", "Promo", "StoreType", "Assortment", "Month"], index=0)
        e = errs.loc[errs["dimension"] == dim].sort_values("segment")
        fig = go.Figure(go.Bar(x=e["segment"].astype(str), y=e["rmspe_pct"], marker_color=TEAL,
                               text=[f"{v:.1f}%" for v in e["rmspe_pct"]], textposition="outside",
                               customdata=e[["size", "bias_pct"]], hovertemplate="%{x}<br>RMSPE %{y:.1f}%<br>n=%{customdata[0]:,}<br>bias %{customdata[1]:+.1f}%<extra></extra>"))
        fig.update_layout(**PLOT_LAYOUT, height=340, showlegend=False, xaxis=dict(showgrid=False, title=""),
                          yaxis=dict(title="RMSPE (%)", gridcolor=GRID, range=[0, max(e["rmspe_pct"]) * 1.25]))
        st.plotly_chart(fig, width="stretch")

    st.markdown("#### Feature importance (final model trained on all open store-days)")
    imp = D["importance"].head(12).copy()
    imp["label"] = imp["feature"].map(lambda f: PRETTY_FEATURES.get(f, f.replace("_", " ").title()))
    fig = go.Figure(go.Bar(
        x=imp["gain_share_pct"][::-1], y=imp["label"][::-1], orientation="h", marker_color=TEAL,
        text=[f"{v:.1f}%" for v in imp["gain_share_pct"][::-1]], textposition="outside",
    ))
    fig.update_layout(**PLOT_LAYOUT, height=360, showlegend=False,
                      xaxis=dict(title="Share of total gain (%)", gridcolor=GRID, range=[0, imp["gain_share_pct"].max() * 1.25]),
                      yaxis=dict(title="", automargin=True))
    st.plotly_chart(fig, width="stretch")
    st.caption("Store-level demand (mean sales, day-of-week shape, recent trend) dominates; promo and the calendar seasonality carry the rest.")

    insight(f"<b>Why is RMSPE ~{BT['lgbm_rmspe_fold3']*100:.0f}% and not lower?</b> Daily store sales are noisy — one quiet Saturday or a local event moves a single store by 30–40%. "
            "The last fold also steps into the July summer slowdown: its bias is "
            f"<b>{BT['fold3_bias_pct']:+.1f}%</b>, meaning the model slightly over-forecasts on average during a declining season. "
            "That is exactly what the store-level recent-trend feature is for, and it is the first thing I would improve with a stronger trend model.")


# =====================================================================
# Page 4 — Store Forecast
# =====================================================================
elif page == "Store Forecast":
    st.markdown("## Store Forecast")
    st.markdown(
        '<div class="hero-sub">A forecast only matters store by store. Pick a store to see the last 12 weeks of actuals, '
        'how the model did on the June–July backtest for that store, and the 7-week forward forecast for August – September 2015.</div>',
        unsafe_allow_html=True,
    )

    summary = D["summary"].copy()
    test = D["test"].copy()
    valid = D["val"].copy()
    recent = D["recent"].copy()

    test_stores = summary.sort_values("forecast_total_all_days", ascending=False)
    store = st.selectbox(
        "Store (856 stores in the forecast horizon)",
        sorted(test_stores["Store"].astype(int).unique().tolist()),
        format_func=lambda s: f"Store {s} · type {test_stores.loc[test_stores['Store'] == s, 'StoreType'].iloc[0]} · forecast {test_stores.loc[test_stores['Store'] == s, 'forecast_mean_per_open_day'].iloc[0]:,.0f}/open day",
    )
    row = summary.loc[summary["Store"] == store].iloc[0]

    cols = st.columns(4)
    kpi(cols[0], "Forecast total (1 Aug – 17 Sep)", f"{row['forecast_total_all_days']:,.0f}",
        f"{int(row['open_days'])} open days · {int(row['promo_days'])} promo days · Ø {row['forecast_mean_per_open_day']:,.0f}/open day")
    kpi(cols[1], "vs last 6 weeks actual", f"{row['expected_growth_pct']:+.1f}%",
        f"Ø {row['forecast_mean_per_open_day']:,.0f} vs {row['recent_mean_per_open_day']:,.0f} in 20 Jun – 31 Jul", danger=bool(row["expected_growth_pct"] < 0))
    kpi(cols[2], "Backtest RMSPE (this store)", f"{row['store_rmspe_pct']:.1f}%",
        f"bias {row['store_bias_pct']:+.1f}% on 20 Jun – 31 Jul 2015")
    kpi(cols[3], "Promo vs non-promo forecast", f"{row['forecast_promo_mean']:,.0f} / {row['forecast_nonpromo_mean']:,.0f}",
        f"Ø per open day · type {row['StoreType']} · distance to competitor {row['CompetitionDistance']:,.0f} m")

    hist = recent.loc[recent["Store"] == store].sort_values("Date")
    v = valid.loc[(valid["Store"] == store) & (valid["Open"] == 1)].sort_values("Date")
    t = test.loc[(test["Store"] == store) & (test["Open"] == 1)].sort_values("Date")
    tr_actual = hist.loc[hist["Open"] == 1]

    fig = go.Figure()
    fig.add_trace(go.Scatter(x=tr_actual["Date"], y=tr_actual["Sales"], mode="lines", name="Actual sales (train)",
                             line=dict(color=NAVY, width=2.2), hovertemplate="%{x|%d %b}<br>Actual %{y:,.0f}<extra></extra>"))
    fig.add_trace(go.Scatter(x=v["Date"], y=v["Forecast"], mode="lines", name="Backtest forecast (Jun–Jul)",
                             line=dict(color=TEAL, width=2.2, dash="dash"), hovertemplate="%{x|%d %b}<br>Backtest %{y:,.0f}<extra></extra>"))
    fig.add_trace(go.Scatter(x=t["Date"], y=t["Forecast"], mode="lines", name="Forward forecast (Aug–Sep)",
                             line=dict(color=CORAL, width=2.4), hovertemplate="%{x|%d %b}<br>Forecast %{y:,.0f}<extra></extra>"))
    promo_tr = tr_actual.loc[tr_actual["Promo"] == 1]
    fig.add_trace(go.Scatter(x=promo_tr["Date"], y=promo_tr["Sales"], mode="markers", name="Promo day (actual)",
                             marker=dict(color=AMBER, size=5, symbol="circle")))
    fig.add_vline(x="2015-08-01", line_dash="dot", line_color=SLATE)
    fig.add_annotation(x="2015-08-01", y=1.03, yref="paper", text="Forecast starts", showarrow=False,
                       xanchor="left", font=dict(size=11, color=SLATE))
    fig.update_layout(**PLOT_LAYOUT, height=420, xaxis=dict(title="", gridcolor=GRID),
                      yaxis=dict(title="Daily sales", gridcolor=GRID, zeroline=False))
    st.plotly_chart(fig, width="stretch")
    st.caption("Naval line = actual sales in the last 12 weeks of training. Dashed teal = model forecast for 20 Jun – 31 Jul (backtest). "
               "Coral = forward forecast for 1 Aug – 17 Sep. Markers show promo days in the history.")

    c1, c2 = st.columns([1.3, 1])
    with c1:
        st.markdown("##### Daily forward forecast")
        disp = t[["Date", "DayOfWeek", "Promo", "StateHoliday", "SchoolHoliday", "Forecast"]].copy()
        disp["Date"] = disp["Date"].dt.strftime("%Y-%m-%d")
        disp["DayOfWeek"] = disp["DayOfWeek"].map(DOW_LABELS)
        st.dataframe(
            disp.rename(columns={"DayOfWeek": "Day", "Promo": "Promo", "StateHoliday": "State holiday",
                                 "SchoolHoliday": "School holiday", "Forecast": "Forecast sales"})
            .style.format({"Forecast sales": "{:,.0f}"}),
            hide_index=True, width="stretch", height=360,
        )
        st.download_button(
            f"⬇️ Download store {store} forecast (CSV)",
            data=t[["Date", "Store", "DayOfWeek", "Open", "Promo", "Forecast"]].to_csv(index=False).encode("utf-8"),
            file_name=f"rossmann_store_{store}_forecast.csv", mime="text/csv",
        )
    with c2:
        st.markdown("##### Model reliability for this store")
        st.markdown(
            f"""
<div class="method-card">
<b>Store {int(store)}</b> · type {row['StoreType']} · assortment {row['Assortment']} · Promo2 {'yes' if int(row['Promo2']) == 1 else 'no'}<br><br>
<b>Backtest:</b> forecast <b>{row['valid_forecast']:,.0f}</b> vs actual <b>{row['valid_sales']:,.0f}</b> over the 6-week backtest
({row['store_bias_pct']:+.1f}% bias, {row['store_rmspe_pct']:.1f}% RMSPE).<br><br>
<b>Forward:</b> forecast <b>{row['forecast_total_all_days']:,.0f}</b> across {int(row['open_days'])} open days; last 6 weeks averaged
<b>{row['recent_mean_per_open_day']:,.0f}</b> per open day.
</div>
""",
            unsafe_allow_html=True,
        )
        st.markdown("##### Extremes across stores")
        ext = summary.sort_values("forecast_total_all_days", ascending=False)
        top = ext.head(5)[["Store", "StoreType", "forecast_total_all_days", "expected_growth_pct", "store_rmspe_pct"]]
        bot = ext.tail(5)[["Store", "StoreType", "forecast_total_all_days", "expected_growth_pct", "store_rmspe_pct"]]
        tabs = st.tabs(["Top 5 forecast", "Bottom 5 forecast"])
        for tab, df_ext in zip(tabs, [top, bot]):
            with tab:
                st.dataframe(
                    df_ext.rename(columns={"StoreType": "Type", "forecast_total_all_days": "Forecast (6 wks)", "expected_growth_pct": "Growth vs recent (%)", "store_rmspe_pct": "Backtest RMSPE (%)"})
                    .style.format({"Forecast (6 wks)": "{:,.0f}", "Growth vs recent (%)": "{:+.1f}%", "Backtest RMSPE (%)": "{:.1f}%"}, na_rep="—"),
                    hide_index=True, width="stretch",
                )
    st.caption(f"Across all 856 forecast stores, the median expected change vs the last six weeks is {M['test_forecast']['median_expected_growth_pct']:+.1f}% — "
               "the seasonal summer dip is visible in the forecasts, not just in history.")


# =====================================================================
# Page 5 — Inventory Simulator
# =====================================================================
elif page == "Inventory Simulator":
    st.markdown("## Inventory Simulator")
    st.markdown(
        '<div class="hero-sub">A forecast is only worth something when it changes an order. This simulator turns the June–July backtest forecasts '
        'into a periodic-review replenishment policy (review every R days, order up to S), runs it against real demand store by store, '
        'and prices the trade-off between holding stock and losing sales.</div>',
        unsafe_allow_html=True,
    )

    val = D["val"][["Store", "Date", "Open", "Sales", "Forecast"]].copy()
    val = val.sort_values(["Store", "Date"]).reset_index(drop=True)

    defaults = INV_DEFAULTS
    with st.container():
        c1, c2, c3, c4, c5 = st.columns(5)
        with c1:
            sl = st.slider("Service level target", 0.80, 0.995, float(defaults["service_level"]), step=0.005, format="%.3f")
        with c2:
            lead = st.slider("Lead time (days)", 1, 14, int(defaults["lead_time_days"]))
        with c3:
            review = st.slider("Review period (days)", 1, 14, int(defaults["review_period_days"]))
        with c4:
            hold = st.slider("Holding cost (% of value per day)", 0.01, 0.20, float(defaults["holding_rate_daily_pct"]), step=0.01) / 100
        with c5:
            margin = st.slider("Gross margin (% of sales)", 10, 50, int(defaults["margin_pct"]), step=5) / 100

    @st.cache_data(show_spinner=False)
    def _run(service_level: float, lead: int, review: int, hold: float, margin: float):
        summary, per_store = simulate_inventory(
            val, service_level=service_level, lead_time_days=lead, review_period_days=review,
            holding_rate_daily=hold, margin=margin,
        )
        curve = service_level_curve(
            val, [0.80, 0.85, 0.90, 0.95, 0.975, 0.99, 0.995], lead_time_days=lead, review_period_days=review,
            holding_rate_daily=hold, margin=margin,
        )
        lt_rows = []
        for lt in [1, 2, 4, 7, 10, 14]:
            s_lt, _ = simulate_inventory(
                val, service_level=service_level, lead_time_days=lt, review_period_days=review,
                holding_rate_daily=hold, margin=margin,
            )
            lt_rows.append({
                "lead_time_days": lt, "fill_rate_pct": s_lt["fill_rate_pct"], "stockout_days_pct": s_lt["stockout_days_pct"],
                "avg_inventory_days": s_lt["avg_inventory_days"], "avg_inventory_per_store": s_lt["avg_inventory_per_store"],
                "holding_cost_pct_of_demand": s_lt["holding_cost_pct_of_demand"],
                "lost_margin_pct_of_demand": s_lt["lost_margin_pct_of_demand"],
                "total_cost_pct_of_demand": s_lt["total_cost_pct_of_demand"],
                "net_contribution_pct_of_demand": s_lt["net_contribution_pct_of_demand"],
            })
        return summary, per_store, curve, pd.DataFrame(lt_rows)

    summary, per_store, curve, lt_sweep = _run(sl, lead, review, hold, margin)

    cols = st.columns(4)
    kpi(cols[0], "Fill rate achieved", f"{summary['fill_rate_pct']:.2f}%", f"target service level {summary['service_level_target_pct']:.1f}% · z = {summary['z_value']:.2f}")
    kpi(cols[1], "Stockout days", f"{summary['stockout_days_pct']:.1f}%", f"lost sales {summary['lost_margin_pct_of_demand']:.2f}% of demand (at {margin*100:.0f}% margin)", danger=True)
    kpi(cols[2], "Avg inventory per store", f"{summary['avg_inventory_per_store']:,.0f}", f"{summary['avg_inventory_days']:.1f} days of supply · holding {summary['holding_cost_pct_of_demand']:.2f}% of demand")
    kpi(cols[3], "Net contribution", f"{summary['net_contribution_pct_of_demand']:.2f}%", f"of demand · gross margin {summary['gross_margin']/summary['demand']*100:.1f}% minus holding cost", danger=False)

    c1, c2 = st.columns(2)
    with c1:
        fig = go.Figure()
        fig.add_trace(go.Scatter(x=curve["service_level_target_pct"], y=curve["holding_cost_pct_of_demand"], mode="lines+markers", name="Holding cost", line=dict(color=TEAL, width=3)))
        fig.add_trace(go.Scatter(x=curve["service_level_target_pct"], y=curve["lost_margin_pct_of_demand"], mode="lines+markers", name="Lost margin (stockouts)", line=dict(color=CORAL, width=3)))
        fig.add_trace(go.Scatter(x=curve["service_level_target_pct"], y=curve["total_cost_pct_of_demand"], mode="lines+markers", name="Total cost", line=dict(color=NAVY, width=3, dash="dash")))
        fig.add_vline(x=sl * 100, line_dash="dash", line_color=SLATE, annotation_text=f"Your target {sl*100:.1f}%", annotation_position="top left")
        fig.update_layout(**PLOT_LAYOUT, height=380, xaxis=dict(title="Cycle service level target (%)", gridcolor=GRID, ticksuffix="%"),
                          yaxis=dict(title="Cost as % of demand value", gridcolor=GRID, ticksuffix="%"))
        st.plotly_chart(fig, width="stretch")
        st.caption("At store level the forecast is accurate, so safety stock is cheap: raising the target from 80% to 99.5% moves holding cost by a few hundredths of a percent of demand. Lost margin shrinks as the target rises.")
    with c2:
        fig = go.Figure()
        fig.add_trace(go.Scatter(x=lt_sweep["lead_time_days"], y=lt_sweep["avg_inventory_days"], mode="lines+markers", name="Inventory days of supply",
                                 line=dict(color=TEAL, width=3), marker=dict(size=7)))
        fig.add_trace(go.Scatter(x=lt_sweep["lead_time_days"], y=lt_sweep["total_cost_pct_of_demand"], mode="lines+markers", name="Total cost (% of demand)",
                                 line=dict(color=CORAL, width=3, dash="dash"), marker=dict(size=7), yaxis="y2"))
        fig.add_vline(x=lead, line_dash="dash", line_color=SLATE, annotation_text=f"Your lead time {lead}d", annotation_position="top left")
        fig.update_layout(**PLOT_LAYOUT, height=380,
                          xaxis=dict(title="Supplier lead time (days)", gridcolor=GRID),
                          yaxis=dict(title="Inventory days of supply", gridcolor=GRID),
                          yaxis2=dict(title="Total cost (% of demand)", overlaying="y", side="right", showgrid=False, ticksuffix="%",
                                      tickfont=dict(color=CORAL), title_font=dict(color=CORAL)))
        st.plotly_chart(fig, width="stretch")
        st.caption(f"At your {sl*100:.1f}% service target, longer lead times force more stock and a higher holding cost. This is the lever worth negotiating with suppliers.")
    st.markdown("#### Lead-time sensitivity at your service level")
    lt_disp = lt_sweep.copy().round(2)
    st.dataframe(lt_disp.rename(columns={
        "lead_time_days": "Lead time (days)", "fill_rate_pct": "Fill rate (%)", "stockout_days_pct": "Stockout days (%)",
        "avg_inventory_days": "Inventory days", "avg_inventory_per_store": "Avg inventory per store",
        "holding_cost_pct_of_demand": "Holding cost (% of demand)", "lost_margin_pct_of_demand": "Lost margin (% of demand)",
        "total_cost_pct_of_demand": "Total cost (% of demand)", "net_contribution_pct_of_demand": "Net contribution (% of demand)",
    }).style.format({"Fill rate (%)": "{:.2f}", "Stockout days (%)": "{:.2f}", "Inventory days": "{:.2f}",
                     "Avg inventory per store": "{:,.0f}", "Holding cost (% of demand)": "{:.2f}",
                     "Lost margin (% of demand)": "{:.2f}", "Total cost (% of demand)": "{:.2f}", "Net contribution (% of demand)": "{:.2f}"}),
                 hide_index=True, width="stretch")

    st.markdown("#### The trade-off table (this configuration)")
    show_curve = curve.copy()
    for c in show_curve.columns:
        if c != "service_level_target_pct":
            show_curve[c] = (show_curve[c] / 100).round(1) if c.endswith("_pct") or c in ("fill_rate_pct", "stockout_days_pct") else show_curve[c].round(1)
    pretty_curve = show_curve.rename(columns={
        "service_level_target_pct": "Target service level (%)", "fill_rate_pct": "Fill rate achieved (%)",
        "stockout_days_pct": "Stockout days (%)", "avg_inventory_per_store": "Avg inventory per store",
        "avg_inventory_days": "Inventory days of supply", "holding_cost_pct_of_demand": "Holding cost (% of demand)",
        "lost_margin_pct_of_demand": "Lost margin (% of demand)", "net_contribution_pct_of_demand": "Net contribution (% of demand)",
        "total_cost_pct_of_demand": "Total cost (% of demand)",
    })
    st.dataframe(pretty_curve.style.format({
        "Avg inventory per store": "{:,.0f}", "Inventory days of supply": "{:.1f}",
        "Holding cost (% of demand)": "{:.2f}", "Lost margin (% of demand)": "{:.2f}",
        "Net contribution (% of demand)": "{:.2f}", "Total cost (% of demand)": "{:.2f}",
    }), hide_index=True, width="stretch")

    st.markdown("#### Store-level results (worst 15 by lost margin)")
    ps = per_store.sort_values("lost_margin", ascending=False).head(15).copy()
    ps_disp = ps[["Store", "open_days", "fill_rate_pct", "stockout_days_pct", "avg_inventory", "avg_inventory_days",
                  "holding_cost", "lost_margin", "net_contribution"]].rename(columns={
        "Store": "Store", "open_days": "Open days", "fill_rate_pct": "Fill rate (%)", "stockout_days_pct": "Stockout days (%)",
        "avg_inventory": "Avg inventory", "avg_inventory_days": "Inventory days", "holding_cost": "Holding cost",
        "lost_margin": "Lost margin", "net_contribution": "Net contribution",
    })
    st.dataframe(ps_disp.style.format({
        "Store": "{:.0f}", "Open days": "{:,.0f}", "Fill rate (%)": "{:.1f}", "Stockout days (%)": "{:.1f}",
        "Avg inventory": "{:,.0f}", "Inventory days": "{:.1f}", "Holding cost": "{:,.0f}", "Lost margin": "{:,.0f}",
        "Net contribution": "{:,.0f}",
    }), hide_index=True, width="stretch", height=340)
    st.download_button("⬇️ Download store-level simulation (CSV)", data=per_store.round(2).to_csv(index=False).encode("utf-8"),
                       file_name="inventory_simulation_store_level.csv", mime="text/csv")

    best_row = curve.loc[curve["total_cost_pct_of_demand"].idxmin()]
    row_lead2 = lt_sweep.loc[lt_sweep["lead_time_days"] == 2].iloc[0]
    row_lead14 = lt_sweep.loc[lt_sweep["lead_time_days"] == 14].iloc[0]
    row_90 = curve.loc[np.isclose(curve["service_level_target_pct"], 90)].iloc[0]
    insight(
        f"<b>What the numbers say.</b> At your target, fill rate is <b>{summary['fill_rate_pct']:.2f}%</b> with <b>{summary['avg_inventory_days']:.1f} days</b> of supply. "
        f"Compared with a 90% target (fill {row_90['fill_rate_pct']:.2f}%), raising the target to {summary['service_level_target_pct']:.1f}% costs about "
        f"<b>{summary['holding_cost_pct_of_demand'] - row_90['holding_cost_pct_of_demand']:+.2f} pp</b> of demand in holding and saves "
        f"<b>{row_90['lost_margin_pct_of_demand'] - summary['lost_margin_pct_of_demand']:.2f} pp</b> in lost margin. With an accurate forecast, service is cheap."
    )
    insight(
        f"<b>Lead time is the real lever.</b> At the same service level, a 2-day lead time needs <b>{row_lead2['avg_inventory_days']:.1f}</b> inventory days "
        f"({row_lead2['total_cost_pct_of_demand']:.2f}% total cost), while a 14-day lead time needs <b>{row_lead14['avg_inventory_days']:.1f}</b> days "
        f"({row_lead14['total_cost_pct_of_demand']:.2f}% total cost). Total cost is lowest at the {best_row['service_level_target_pct']:.1f}% target on this grid, but the curve is flat — "
        "the decision is about acceptable stockouts and supplier terms, not about picking the argmin.", danger=True)
    insight("<b>What the simulator assumes (say this):</b> demand is met from stock or lost (no back-orders); holding cost is a fixed % of inventory value per day; "
            "lost sales cost the gross margin; forecast-error sigma is the store's backtest RMSE shrunk toward the global RMSE; the system starts at its steady-state order-up-to level. "
            "It ignores supplier minimum order quantities, shelf-life, warehouse capacity, goodwill loss and quantity discounts.")


# =====================================================================
# Page 6 — Methodology
# =====================================================================
else:
    st.markdown("## Methodology")
    st.markdown('<div class="hero-sub">Everything an interviewer or reviewer needs to reproduce the numbers and poke holes in them.</div>', unsafe_allow_html=True)

    q = M["data_quality"]
    ds = M["dataset"]
    st.markdown("#### 1 · Data and ETL")
    st.markdown(
        """
        Three tables from the Rossmann Store Sales dataset (Kaggle):
        - **`train.csv`** — 1,017,209 store-days, 1,115 stores, 1 Jan 2013 – 31 Jul 2015: `Sales`, `Customers`, `Open`, `Promo`, `StateHoliday`, `SchoolHoliday`.
        - **`test.csv`** — 41,088 store-days, **856 stores**, 1 Aug – 17 Sep 2015 (48 days) — the forecast horizon.
        - **`store.csv`** — store metadata: type, assortment, competitor distance and open date, Promo2 programme and start week.

        Cleaning and joins (one row per store-day):
        - `StateHoliday` has mixed types (`'0'`, `0`, `'0.0'`, `'a'`, `'b'`, `'c'`) → normalised to `{'0','a','b','c'}`.
        - Store metadata is merged on `Store`; missing values stay missing for LightGBM (competitor distance is missing for 3 stores; 354 stores have no competitor-open date; 544 have no Promo2 start).
        - Derived date/competition/promo features: months since the competitor opened, months of Promo2 tenure, whether the current month is an active Promo2 month.
        - Modelling only uses **open days with Sales > 0**: 844,338 of 1,017,209 store-days (83.0% open; 54 open days had zero sales). Closed days are forecast as 0.
        """
    )
    st.dataframe(pd.DataFrame({
        "Check": [
            "Train store-days", "Stores in train", "Train period", "Test store-days", "Stores in test", "Test period",
            "Open days", "Closed days", "Open share", "Open but zero sales", "Open with sales > 0 (modelled)",
            "Stores ever open on Sunday", "Promo share of open days",
        ],
        "Value": [
            f"{q['raw']['train_rows']:,}", f"{q['raw']['train_stores']:,}", f"{q['raw']['train_start']} → {q['raw']['train_end']}",
            f"{q['raw']['test_rows']:,}", f"{q['raw']['test_stores']:,}", f"{q['raw']['test_start']} → {q['raw']['test_end']}",
            f"{q['open_days']['train_open_rows']:,}", f"{q['open_days']['train_closed_rows']:,}", f"{q['open_days']['open_share_pct']:.1f}%",
            f"{q['open_days']['open_but_zero_sales_rows']}", f"{q['open_days']['train_open_with_sales_rows']:,}",
            f"{q['open_days']['stores_ever_open_sunday']} of {q['open_days']['total_stores_in_train']}",
            f"{q['promo_share_pct']:.1f}%",
        ],
    }), hide_index=True, width="stretch")

    st.markdown("#### 2 · Features — and why there are no sales lags")
    st.markdown(
        f"""
        A 7-week-ahead forecast cannot use a store's sales from yesterday — they don't exist at prediction time. So the model uses only information known in advance ({ds['features']} features):
        - **Calendar:** day of week, day of month, month, week of year, day of year, year, month-start/end, quarter-end.
        - **Events:** `Promo` (known in advance), `SchoolHoliday`, `StateHoliday`.
        - **Store metadata:** store type, assortment, distance to competitor, months since competitor opened, Promo2 status/tenure/active month.
        - **Store profile from history only:** mean/median log sales, volatility, mean customers, sales per customer, open ratio, promo log-uplift, last-90-days vs overall trend, and 7 store-specific day-of-week ratios.

        The profile is recomputed from sales **before each forecast window**, so a backtest fold never sees its own validation period. LightGBM also treats the three categorical event/store fields as categoricals (no target encoding).
        """
    )

    st.markdown("#### 3 · Validation design (rolling-origin backtest)")
    st.markdown(
        f"""
        - **Three folds**, each a **42-day (6-week)** window ending at the end of the training period:
          Fold 1: 28 Mar – 8 May 2015 · Fold 2: 9 May – 19 Jun 2015 · Fold 3: 20 Jun – 31 Jul 2015.
        - For each fold, **everything is trained on data strictly before the window**. The store profile for the fold is computed from that same past history.
        - **Early stopping without peeking:** a second 6-week window inside the training history (the 6 weeks immediately before the fold) chooses the number of trees; the model is then refit on all pre-window history with that many trees and predicts the evaluation window.
        - **Final model:** same procedure on all data — early-stop on 20 Jun – 31 Jul 2015, refit on 100% of train (844,338 open store-days) with **{M['final_model']['trees']} trees**, then forecast the test set.
        - **Metrics are computed on open days with actual Sales > 0** (the Kaggle Rossmann convention).
        - Fold 3 is the most comparable to the test period: RMSPE **{BT['lgbm_rmspe_fold3']*100:.2f}%** across all 1,115 stores, and **{BT['lgbm_rmspe_fold3_test_stores']*100:.2f}%** restricted to the 856 stores in the test set.
        """
    )

    st.markdown("#### 4 · Metrics")
    st.dataframe(pd.DataFrame({
        "Metric": ["RMSPE (primary)", "WMAPE", "MAE", "Bias", "RMSE"],
        "Definition": [
            "sqrt(mean(((forecast − actual) / actual)²)) — Kaggle Rossmann metric; penalises % errors equally across big and small stores.",
            "sum(|forecast − actual|) / sum(actual) — a size-weighted % error; more stable for business conversations.",
            "mean(|forecast − actual|) in sales units.",
            "mean((forecast − actual) / actual): positive = over-forecast, negative = under-forecast.",
            "sqrt(mean((forecast − actual)²)) in sales units — used as the LightGBM training loss on log1p(Sales).",
        ],
    }), hide_index=True, width="stretch")

    st.markdown("#### 5 · Models")
    st.markdown(
        """
        - **Naive baseline:** store geometric-mean sales × that store's day-of-week ratio. No promo, no calendar, no seasonality.
        - **Ridge regression:** linear model on the same features (median imputation + standardisation + one-hot), trained on log1p(Sales).
        - **LightGBM (selected):** gradient-boosted trees on log1p(Sales) — L2 loss on log sales is close to minimising relative error and handles multiplicative seasonality; predictions are expm1-transformed back and clipped at 0.
        - Ensemble of two seeds or blending with a neural net is a next step; I kept one model so every number is explainable.
        """
    )

    st.markdown("#### 6 · Inventory simulator formulas")
    st.markdown(
        f"""
        - **Forecast error** per store: sigma = RMSE of (actual − forecast) on the backtest window, shrunk toward the global RMSE with a 10-observation prior.
        - **Safety stock:** `SS = z × sigma × sqrt(R + L)` where z = NormalDist().inv_cdf(service level), R = review period, L = lead time.
        - **Order-up-to level:** `S = sum(forecast over the next R + L days) + SS`; order quantity = max(0, S − inventory position), where position = on-hand + in-transit.
        - **Policy:** review every R days (staggered across stores), order arrives after L days. On-hand meets demand; unmet demand is lost.
        - **Holding cost** = 0.05% of end-of-day inventory value per day (≈18%/yr at default); **stockout cost** = margin × lost sales; **net contribution** = margin × fulfilled sales − holding cost.
        - Defaults: service level 95%, lead time 7 days, review period 7 days, holding 0.05%/day, margin 25%.
        - Results at defaults: fill rate **{INV_DEFAULT['fill_rate_pct']:.2f}%**, stockout days **{INV_DEFAULT['stockout_days_pct']:.1f}%**, inventory **{INV_DEFAULT['avg_inventory_days']:.1f} days** of supply, holding **{INV_DEFAULT['holding_cost_pct_of_demand']:.2f}%** + lost margin **{INV_DEFAULT['lost_margin_pct_of_demand']:.2f}%** = **{INV_DEFAULT['total_cost_pct_of_demand']:.2f}%** of demand; net contribution **{INV_DEFAULT['net_contribution_pct_of_demand']:.2f}%**.
        - Lead time is the bigger lever: at the same 95% service target, a 2-day lead time needs ~4.1 inventory days vs ~7.2 days at 14 days (see `outputs/tables/inventory_leadtime.csv`).
        """
    )

    st.markdown("#### 7 · Limitations (say these before the interviewer does)")
    st.markdown(
        """
        - **No lags or external signals.** A 7-week horizon excludes recent-sales lags and competitor/promo calendars beyond what the data gives. The model relies on calendar + store profile; a production system would add leading indicators (weather, local events, marketing calendar) and re-forecast weekly.
        - **Public 2013–2015 data.** Promo mechanics and store estate have changed; the numbers are a method demonstration, not current benchmarks.
        - **Kaggle test covers only 856 of 1,115 stores.** Forecasts exist for those 856; validation covers all 1,115.
        - **Validation uses 1,115 stores while the test has 856**, so I report both RMSPE numbers (all stores and the 856-store subset).
        - **July drift.** Fold 3 over-forecasts slightly (bias shown in the backtest table) as sales step down into summer; a stronger trend or month-transition feature is the first improvement.
        - **Inventory model is a stylised (R, S) policy.** No minimum order quantities, shelf-life, capacity, quantity discounts, back-orders or supplier reliability; demand is in sales-value units because the dataset is anonymised.
        - **Simulation uses backtest forecasts as the demand forecast**, not a perfect future forecast — which is the right way to stress-test a replenishment policy.
        """
    )

    st.markdown("#### 8 · Reproduce")
    st.code(
        "python src/etl.py        # raw CSVs → train_base / test_base parquet + data_quality.json (~2s)\n"
        "python src/train.py     # 3-fold rolling backtest, final model, forecast, inventory simulation, figures (~8-10 min)\n"
        "streamlit run dashboard/app.py\n"
        "pytest -q               # invariant tests",
        language="bash",
    )
    st.caption("Source: Rossmann Store Sales (Kaggle: pratyushakar/rossmann-store-sales mirror). Raw data is not committed. "
               "models/model_lgbm.txt is local-only; the dashboard reads committed CSV/JSON outputs only.")
