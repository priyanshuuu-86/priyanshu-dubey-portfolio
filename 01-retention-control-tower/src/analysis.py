"""Analysis layer for the Retention Control Tower.

Outputs
-------
- outputs/tables/monthly_kpis.csv          (DuckDB SQL)
- outputs/tables/customer_pareto.csv       (DuckDB SQL)
- outputs/tables/country_summary.csv       (DuckDB SQL)
- outputs/tables/rfm_summary.csv
- outputs/tables/risk_summary.csv
- outputs/tables/at_risk_accounts.csv
- outputs/tables/cohort_retention.csv
- outputs/tables/cohort_sizes.csv
- outputs/tables/backtest_summary.csv
- outputs/tables/customer_features.csv
- outputs/figures/*.png
- outputs/metrics.json

Run after etl.py:
    python src/analysis.py
"""
from __future__ import annotations

import json
import warnings
from pathlib import Path

import duckdb
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker as mtick
import numpy as np
import pandas as pd
import seaborn as sns

from config import (
    BACKTEST_AS_OF,
    DATA_PROCESSED,
    FIGURES,
    LAST_COMPLETE_CUTOFF,
    LAST_COMPLETE_MONTH,
    OUTPUTS,
    SNAPSHOT_AS_OF,
    SNAPSHOT_DATE,
    SQL_DIR,
    TABLES,
)

warnings.filterwarnings("ignore")

# ---- Design system ------------------------------------------------------
NAVY = "#12263A"
TEAL = "#0E7C86"
AQUA = "#5FB7B2"
AMBER = "#E9A23B"
CORAL = "#D95D39"
SLATE = "#64748B"
LIGHT = "#EEF3F7"
RISK_COLORS = {"High": CORAL, "Medium": AMBER, "Low": TEAL}
SEGMENT_COLORS = {
    "Champions": "#0E7C86",
    "Loyal Customers": "#2A9D8F",
    "Potential Loyalists": "#5FB7B2",
    "New / Recent": "#8ECFC9",
    "Needs Attention": "#E9A23B",
    "At Risk (RFM)": "#E9834A",
    "Can't Lose Them": "#D95D39",
    "Hibernating": "#8C5E58",
    "Other": "#94A3B8",
}
plt.rcParams.update({
    "figure.dpi": 150,
    "savefig.dpi": 180,
    "font.family": "DejaVu Sans",
    "axes.titlesize": 13,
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

GBP = mtick.FuncFormatter(lambda x, _: f"£{x/1e6:.1f}M" if abs(x) >= 1e6 else f"£{x/1e3:.0f}k")


def pct(x, digits=1):
    return f"{x:.{digits}f}%"


# =====================================================================
# 1. SQL layer with DuckDB
# =====================================================================
def run_sql_layer() -> dict[str, pd.DataFrame]:
    con = duckdb.connect()
    parquet = str(DATA_PROCESSED / "customer_sales.parquet").replace("'", "''")
    con.execute(
        f"CREATE VIEW customer_sales AS SELECT * FROM read_parquet('{parquet}')"
    )
    out = {}
    for name, path in {
        "monthly": "monthly_kpis.sql",
        "pareto": "customer_pareto.sql",
        "country": "country_summary.sql",
    }.items():
        query = (SQL_DIR / path).read_text()
        df = con.execute(query).df()
        df.to_csv(TABLES / f"{path.replace('.sql', '')}.csv", index=False)
        out[name] = df
    con.close()
    return out


# =====================================================================
# 2. Customer feature engineering + RFM + risk scoring
# =====================================================================
def _country_mode(g: pd.Series) -> str:
    """Most frequent country for a customer (fallback: first)."""
    vc = g.value_counts()
    return str(vc.index[0]) if len(vc) else "Unknown"


def build_customer_features(sales: pd.DataFrame, as_of: str) -> pd.DataFrame:
    """Point-in-time customer features using only data <= as_of.

    Windows:
      - trailing 12 months: (as_of - 365d, as_of]
      - last 90 days:       (as_of - 90d, as_of]
      - prior 90 days:      (as_of - 180d, as_of - 90d]
    """
    as_of = pd.Timestamp(as_of)
    snapshot_next_day = as_of.normalize() + pd.Timedelta(days=1)
    hist = sales.loc[sales["invoice_date"] <= as_of].copy()

    base = (
        hist.groupby("customer_id")
        .agg(
            last_purchase=("invoice_date", "max"),
            first_purchase=("invoice_date", "min"),
        )
    )
    base["country"] = hist.groupby("customer_id")["country"].agg(_country_mode)
    base["recency_days"] = (snapshot_next_day - base["last_purchase"].dt.normalize()).dt.days
    base["tenure_days"] = (as_of.normalize() - base["first_purchase"].dt.normalize()).dt.days

    # Trailing 12 months
    w12 = hist.loc[hist["invoice_date"] > as_of - pd.Timedelta(days=365)]
    f12 = w12.groupby("customer_id").agg(
        freq_12m=("invoice", "nunique"),
        monetary_12m=("revenue", "sum"),
        units_12m=("quantity", "sum"),
    )
    base = base.join(f12, how="left")
    base[["freq_12m", "monetary_12m", "units_12m"]] = (
        base[["freq_12m", "monetary_12m", "units_12m"]].fillna(0)
    )
    base["aov_12m"] = np.where(
        base["freq_12m"] > 0, base["monetary_12m"] / base["freq_12m"], 0.0
    )

    # Recent vs prior 90 days
    last90 = hist.loc[hist["invoice_date"] > as_of - pd.Timedelta(days=90)]
    prior90 = hist.loc[
        (hist["invoice_date"] > as_of - pd.Timedelta(days=180))
        & (hist["invoice_date"] <= as_of - pd.Timedelta(days=90))
    ]
    base["last_90d_revenue"] = last90.groupby("customer_id")["revenue"].sum()
    base["prior_90d_revenue"] = prior90.groupby("customer_id")["revenue"].sum()
    base[["last_90d_revenue", "prior_90d_revenue"]] = (
        base[["last_90d_revenue", "prior_90d_revenue"]].fillna(0.0)
    )
    base["revenue_change_90d_pct"] = np.where(
        base["prior_90d_revenue"] > 0,
        100 * (base["last_90d_revenue"] / base["prior_90d_revenue"] - 1),
        np.nan,
    )
    return base.reset_index()


def score_customers(features: pd.DataFrame) -> pd.DataFrame:
    """Add RFM scores/segments and a transparent 0-85 retention risk score.

    Only customers with >= 1 order in the trailing 12 months are scored
    (the 'active base'). Lapsed customers are reported separately.
    """
    df = features.loc[features["freq_12m"] > 0].copy()

    # Rank-based quintiles are robust to tied values (many 1-order buyers).
    df["r_score"] = pd.qcut(df["recency_days"].rank(method="first"), 5, labels=[5, 4, 3, 2, 1]).astype(int)
    df["f_score"] = pd.qcut(df["freq_12m"].rank(method="first"), 5, labels=[1, 2, 3, 4, 5]).astype(int)
    df["m_score"] = pd.qcut(df["monetary_12m"].rank(method="first"), 5, labels=[1, 2, 3, 4, 5]).astype(int)
    df["rfm_score"] = df["r_score"].astype(str) + df["f_score"].astype(str) + df["m_score"].astype(str)

    def segment(row) -> str:
        r, f, m = row["r_score"], row["f_score"], row["m_score"]
        if r >= 4 and f >= 4 and m >= 4:
            return "Champions"
        if r >= 3 and f >= 4:
            return "Loyal Customers"
        if r >= 4 and f >= 2:
            return "Potential Loyalists"
        if r >= 4 and f == 1:
            return "New / Recent"
        if r <= 2 and m >= 4:
            return "Can't Lose Them"
        if r <= 2 and f >= 3:
            return "At Risk (RFM)"
        if r <= 2 and f <= 2:
            return "Hibernating"
        if r == 3 and f <= 2:
            return "Needs Attention"
        return "Other"

    df["rfm_segment"] = df.apply(segment, axis=1)

    # ---- Transparent risk score (max 85 points) -------------------------
    # Recency (max 50): long silence is the strongest churn signal.
    recency_points = np.select(
        [
            df["recency_days"] > 180,
            df["recency_days"] > 120,
            df["recency_days"] > 90,
            df["recency_days"] > 60,
            df["recency_days"] > 30,
        ],
        [50, 35, 25, 15, 5],
        default=0,
    )
    # Revenue decline (max 35): last 90d vs prior 90d, only if prior spend > 0.
    change = df["revenue_change_90d_pct"]
    decline_points = np.select(
        [
            change.notna() & (change <= -50),
            change.notna() & (change <= -25),
            change.notna() & (change < 0),
        ],
        [35, 20, 10],
        default=0,
    )
    # Value is deliberately NOT part of the risk tier: a healthy, high-value
    # customer should stay Low risk. Value is used separately to prioritise
    # outreach (revenue_at_risk = trailing-12m value of High-risk accounts).
    df["recency_points"] = recency_points.astype(int)
    df["decline_points"] = decline_points.astype(int)
    df["risk_score"] = df["recency_points"] + df["decline_points"]
    df["risk_tier"] = np.select(
        [df["risk_score"] >= 35, df["risk_score"] >= 15],
        ["High", "Medium"],
        default="Low",
    )
    df["at_risk_flag"] = df["risk_tier"].eq("High")
    df["revenue_at_risk"] = np.where(df["at_risk_flag"], df["monetary_12m"], 0.0)
    p50 = df["monetary_12m"].quantile(0.50)
    p80 = df["monetary_12m"].quantile(0.80)
    df["value_tier"] = np.select(
        [df["monetary_12m"] >= p80, df["monetary_12m"] >= p50],
        ["Top 20%", "Mid 30%"],
        default="Bottom 50%",
    )
    return df


# =====================================================================
# 3. Cohort retention
# =====================================================================
def build_cohorts(sales: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    t = sales.loc[sales["invoice_date"] < pd.Timestamp(LAST_COMPLETE_CUTOFF)].copy()
    t["order_month"] = t["invoice_date"].dt.to_period("M")
    first = t.groupby("customer_id")["order_month"].min().rename("cohort")
    t = t.join(first, on="customer_id")
    t["period"] = (t["order_month"] - t["cohort"]).apply(lambda x: x.n)

    unique = t[["customer_id", "cohort", "period"]].drop_duplicates()
    counts = unique.groupby(["cohort", "period"]).size().unstack(fill_value=0)
    all_periods = range(0, int(counts.columns.max()) + 1)
    counts = counts.reindex(columns=all_periods, fill_value=0)
    sizes = counts[0].astype(int)

    last_month = pd.Period(LAST_COMPLETE_MONTH, freq="M")
    retention = counts.div(sizes, axis=0) * 100
    for cohort in retention.index:
        max_period = (last_month - cohort).n
        retention.loc[cohort, retention.columns > max_period] = np.nan

    avg_curve = pd.DataFrame({
        "month_since_first_purchase": list(retention.columns),
        "avg_retention_pct": [retention[c].mean() for c in retention.columns],
        "customers_observed": [int(retention[c].notna().sum()) for c in retention.columns],
    })
    retention_out = retention.copy()
    retention_out.index = retention_out.index.astype(str)
    retention_out.columns = [f"month_{c}" for c in retention_out.columns]
    return retention_out, sizes.rename("cohort_size").reset_index(), avg_curve


# =====================================================================
# 4. Backtest: do risk scores predict next-90-day behaviour?
# =====================================================================
def run_backtest(sales: pd.DataFrame, features: pd.DataFrame) -> pd.DataFrame:
    cutoff = pd.Timestamp(BACKTEST_AS_OF)
    forward = sales.loc[
        (sales["invoice_date"] > cutoff)
        & (sales["invoice_date"] <= cutoff + pd.Timedelta(days=90))
    ]
    fwd = forward.groupby("customer_id")["revenue"].sum().rename("forward_90d_revenue")
    bt = features.join(fwd, on="customer_id")
    bt["forward_90d_revenue"] = bt["forward_90d_revenue"].fillna(0.0)
    bt["retained_90d"] = (bt["forward_90d_revenue"] > 0).astype(int)

    out = (
        bt.groupby("risk_tier")
        .agg(
            customers=("customer_id", "nunique"),
            retained_90d=("retained_90d", "sum"),
            retention_rate_pct=("retained_90d", lambda s: 100 * s.mean()),
            avg_forward_revenue_90d=("forward_90d_revenue", "mean"),
            median_forward_revenue_90d=("forward_90d_revenue", "median"),
            total_forward_revenue_90d=("forward_90d_revenue", "sum"),
            trailing_12m_revenue=("monetary_12m", "sum"),
        )
        .reset_index()
    )
    out["tier_order"] = out["risk_tier"].map({"High": 0, "Medium": 1, "Low": 2})
    out = out.sort_values("tier_order").drop(columns="tier_order")
    return out


# =====================================================================
# 5. Figures
# =====================================================================
def chart_monthly(monthly: pd.DataFrame):
    m = monthly.copy()
    m["month_dt"] = pd.to_datetime(m["month"] + "-01")
    fig, ax = plt.subplots(figsize=(11, 4.6))
    ax.plot(m["month_dt"], m["revenue"], color=TEAL, lw=2.6, marker="o", ms=5, zorder=3)
    ax.fill_between(m["month_dt"], m["revenue"], color=TEAL, alpha=0.10)
    ax.yaxis.set_major_formatter(GBP)
    ax.set_ylim(0, m["revenue"].max() * 1.22)
    for _, row in m.nlargest(2, "revenue").iterrows():
        ax.annotate(
            f"{row['month']}\n£{row['revenue']/1e6:.2f}M",
            xy=(row["month_dt"], row["revenue"]),
            xytext=(0, 14), textcoords="offset points", ha="center", fontsize=8.5,
            color=NAVY, fontweight="bold",
            arrowprops=dict(arrowstyle="-", color=SLATE, lw=0.8),
        )
    ax.set_ylabel("Revenue (GBP)")
    ax.grid(axis="y", color="#E2E8F0", lw=0.8)
    ax.set_axisbelow(True)
    ax.xaxis.set_major_locator(matplotlib.dates.MonthLocator(interval=3))
    ax.xaxis.set_major_formatter(matplotlib.dates.DateFormatter("%b\n%Y"))
    fig.suptitle("Revenue peaks every Q4 — then resets sharply in January", x=0.01, ha="left", fontsize=13, fontweight="bold", color=NAVY)
    fig.text(0.01, 0.91, "Monthly revenue from identified customers, Dec 2009 – Nov 2011 (complete months only)",
             fontsize=9.5, color=SLATE)
    fig.tight_layout(rect=[0, 0, 1, 0.90])
    fig.savefig(FIGURES / "01_monthly_revenue_trend.png", bbox_inches="tight")
    plt.close(fig)


def chart_pareto(pareto: pd.DataFrame, total_customers: int):
    p = pareto.sort_values("revenue_rank").copy()
    p["customer_pct"] = 100 * p["revenue_rank"] / len(p)
    fig, ax = plt.subplots(figsize=(8.4, 4.8))
    ax.plot(p["customer_pct"], p["cumulative_revenue_share_pct"], color=NAVY, lw=2.6)
    ax.fill_between(p["customer_pct"], p["cumulative_revenue_share_pct"], color=AQUA, alpha=0.12)
    for mark in [10, 20, 30]:
        share = float(p.loc[p["revenue_rank"] == max(1, round(len(p) * mark / 100)),
                            "cumulative_revenue_share_pct"].iloc[0])
        ax.scatter([mark], [share], color=CORAL, s=34, zorder=4)
        ax.annotate(f"Top {mark}% → {share:.1f}%", xy=(mark, share),
                    xytext=(mark + 2.5, share - 10), fontsize=9, color=NAVY,
                    fontweight="bold", arrowprops=dict(arrowstyle="-", color=SLATE, lw=0.7))
    ax.axhline(80, color=SLATE, ls="--", lw=0.9)
    ax.text(49, 81.5, "80% of revenue", fontsize=8.5, color=SLATE)
    ax.set_xlim(0, 100); ax.set_ylim(0, 102)
    ax.set_xlabel("Share of customers, ranked by lifetime revenue (%)")
    ax.set_ylabel("Cumulative share of revenue (%)")
    ax.yaxis.set_major_formatter(mtick.PercentFormatter())
    ax.xaxis.set_major_formatter(mtick.PercentFormatter())
    ax.set_title("Revenue is concentrated: 20% of customers drive ~77% of revenue", loc="left", pad=30)
    ax.text(0, 1.015, f"Pareto curve across {total_customers:,} identified customers, Dec 2009 – Dec 2011",
            transform=ax.transAxes, fontsize=9.5, color=SLATE)
    ax.grid(color="#E2E8F0", lw=0.8); ax.set_axisbelow(True)
    fig.tight_layout()
    fig.savefig(FIGURES / "02_pareto_curve.png", bbox_inches="tight")
    plt.close(fig)


def chart_rfm(rfm: pd.DataFrame):
    r = rfm.sort_values("revenue_share_pct")
    fig, ax = plt.subplots(figsize=(9.2, 5.4))
    colors = [SEGMENT_COLORS.get(s, SLATE) for s in r["rfm_segment"]]
    bars = ax.barh(r["rfm_segment"], r["revenue_share_pct"], color=colors, height=0.68)
    for bar, (_, row) in zip(bars, r.iterrows()):
        ax.text(bar.get_width() + 0.6, bar.get_y() + bar.get_height() / 2,
                f"{row['revenue_share_pct']:.1f}%  ·  {int(row['customers']):,} customers",
                va="center", fontsize=8.8, color=NAVY)
    ax.set_xlim(0, max(r["revenue_share_pct"]) * 1.42)
    ax.set_xlabel("Share of trailing-12-month revenue (%)")
    ax.set_title("Champions and Loyal Customers carry the revenue base", loc="left", pad=30)
    ax.text(0, 1.015, "RFM segments for the active base (bought in the last 12 months), snapshot 9 Dec 2011",
            transform=ax.transAxes, fontsize=9.5, color=SLATE)
    ax.xaxis.set_major_formatter(mtick.PercentFormatter())
    ax.grid(axis="x", color="#E2E8F0", lw=0.8); ax.set_axisbelow(True)
    fig.tight_layout()
    fig.savefig(FIGURES / "03_rfm_segments.png", bbox_inches="tight")
    plt.close(fig)


def chart_cohorts(retention: pd.DataFrame, avg_curve: pd.DataFrame):
    mat = retention.iloc[:18, :13].copy()
    mat.index = [str(x) for x in mat.index]
    fig, ax = plt.subplots(figsize=(12.2, 7.2))
    sns.heatmap(
        mat, ax=ax, cmap="YlGnBu", vmin=0, vmax=max(35, np.nanmax(mat.values)),
        annot=True, fmt=".0f", annot_kws={"fontsize": 7.2}, linewidths=0.5, linecolor="white",
        cbar_kws={"label": "Retention (%)", "shrink": 0.8},
    )
    fig.suptitle("Month-1 retention drops sharply, then flattens into a loyal core", x=0.01, ha="left", fontsize=13, fontweight="bold", color=NAVY)
    fig.text(0.01, 0.945, "Cohort retention: % of each first-purchase cohort buying again in month N (first 13 months)",
             fontsize=9.5, color=SLATE)
    ax.set_xlabel("Months since first purchase")
    ax.set_ylabel("First-purchase cohort")
    ax.set_xticklabels([str(c) for c in range(13)], rotation=0)
    ax.set_yticklabels(mat.index, rotation=0, fontsize=8.5)
    fig.tight_layout(rect=[0, 0, 1, 0.93])
    fig.savefig(FIGURES / "04_cohort_retention.png", bbox_inches="tight")
    plt.close(fig)


def chart_risk(risk: pd.DataFrame):
    order = ["High", "Medium", "Low"]
    r = risk.set_index("risk_tier").reindex(order).reset_index()
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.5))
    colors = [RISK_COLORS[t] for t in r["risk_tier"]]
    axes[0].bar(r["risk_tier"], r["customers"], color=colors, width=0.62)
    for i, v in enumerate(r["customers"]):
        axes[0].text(i, v + max(r["customers"]) * 0.02, f"{int(v):,}", ha="center", fontsize=9, color=NAVY, fontweight="bold")
    axes[0].set_title("Customers by risk tier", loc="left")
    axes[0].set_ylabel("Customers")
    axes[0].grid(axis="y", color="#E2E8F0", lw=0.8); axes[0].set_axisbelow(True)

    axes[1].bar(r["risk_tier"], r["revenue_12m"] / 1e6, color=colors, width=0.62)
    for i, v in enumerate(r["revenue_12m"] / 1e6):
        axes[1].text(i, v + max(r["revenue_12m"] / 1e6) * 0.02, f"£{v:.2f}M", ha="center", fontsize=9, color=NAVY, fontweight="bold")
    axes[1].set_title("Trailing-12-month revenue by tier", loc="left")
    axes[1].set_ylabel("Revenue (£M)")
    axes[1].grid(axis="y", color="#E2E8F0", lw=0.8); axes[1].set_axisbelow(True)
    fig.suptitle("1 in 3 active customers is High risk — carrying ~21% of active revenue", x=0.01, ha="left", fontsize=13, fontweight="bold", color=NAVY)
    fig.text(0.01, 0.91, "Transparent 0–85 risk score: recency (50) + 90-day revenue decline (35). Value is used separately to prioritise outreach.",
             fontsize=9.2, color=SLATE)
    fig.tight_layout(rect=[0, 0, 1, 0.90])
    fig.savefig(FIGURES / "05_risk_tiers.png", bbox_inches="tight")
    plt.close(fig)


def chart_backtest(bt: pd.DataFrame):
    order = ["High", "Medium", "Low"]
    b = bt.set_index("risk_tier").reindex(order).reset_index()
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.4))
    colors = [RISK_COLORS[t] for t in b["risk_tier"]]
    axes[0].bar(b["risk_tier"], b["retention_rate_pct"], color=colors, width=0.62)
    for i, v in enumerate(b["retention_rate_pct"]):
        axes[0].text(i, v + 1.8, f"{v:.0f}%", ha="center", fontsize=9.5, color=NAVY, fontweight="bold")
    axes[0].set_ylim(0, 100)
    axes[0].set_title("Share buying again in the next 90 days", loc="left")
    axes[0].set_ylabel("Retention (%)")
    axes[0].grid(axis="y", color="#E2E8F0", lw=0.8); axes[0].set_axisbelow(True)

    axes[1].bar(b["risk_tier"], b["avg_forward_revenue_90d"], color=colors, width=0.62)
    for i, v in enumerate(b["avg_forward_revenue_90d"]):
        axes[1].text(i, v + max(b["avg_forward_revenue_90d"]) * 0.02, f"£{v:,.0f}", ha="center", fontsize=9.5, color=NAVY, fontweight="bold")
    axes[1].set_title("Average revenue in the next 90 days", loc="left")
    axes[1].set_ylabel("Revenue (£)")
    axes[1].grid(axis="y", color="#E2E8F0", lw=0.8); axes[1].set_axisbelow(True)
    fig.suptitle("Backtest: High-risk accounts renewed at ~40% vs ~69% for Low risk", x=0.01, ha="left", fontsize=13, fontweight="bold", color=NAVY)
    fig.text(0.01, 0.91, "Scores built on data up to 10 Sep 2011; outcomes observed over the following 90 days",
             fontsize=9.5, color=SLATE)
    fig.tight_layout(rect=[0, 0, 1, 0.90])
    fig.savefig(FIGURES / "06_backtest_validation.png", bbox_inches="tight")
    plt.close(fig)


# =====================================================================
# 6. Main
# =====================================================================
def main():
    FIGURES.mkdir(parents=True, exist_ok=True)
    TABLES.mkdir(parents=True, exist_ok=True)

    quality = json.loads((DATA_PROCESSED / "data_quality.json").read_text())
    sales = pd.read_parquet(DATA_PROCESSED / "customer_sales.parquet")
    sales["invoice_date"] = pd.to_datetime(sales["invoice_date"])

    # ---- SQL analyses ---------------------------------------------------
    sql_out = run_sql_layer()
    monthly, pareto, country = sql_out["monthly"], sql_out["pareto"], sql_out["country"]

    # ---- Customer features at the final snapshot ------------------------
    features_all = build_customer_features(sales, SNAPSHOT_AS_OF)
    features = score_customers(features_all)
    features["snapshot_date"] = SNAPSHOT_DATE
    features = features.sort_values(["at_risk_flag", "revenue_at_risk", "monetary_12m"], ascending=[False, False, False])
    features.to_csv(TABLES / "customer_features.csv", index=False)

    active_count = len(features)
    active_revenue = float(features["monetary_12m"].sum())
    active_ids = set(features["customer_id"])
    lapsed_ids = set(features_all["customer_id"]) - active_ids
    lapsed = features_all.loc[features_all["customer_id"].isin(lapsed_ids)].copy()
    lapsed_historic_revenue = float(
        sales.loc[sales["customer_id"].isin(lapsed_ids), "revenue"].sum()
    )

    # ---- RFM summary ----------------------------------------------------
    rfm = (
        features.groupby("rfm_segment")
        .agg(
            customers=("customer_id", "nunique"),
            revenue_12m=("monetary_12m", "sum"),
            avg_recency_days=("recency_days", "mean"),
            avg_orders_12m=("freq_12m", "mean"),
            avg_12m_value=("monetary_12m", "mean"),
        )
        .reset_index()
    )
    rfm["customer_share_pct"] = 100 * rfm["customers"] / active_count
    rfm["revenue_share_pct"] = 100 * rfm["revenue_12m"] / active_revenue
    rfm = rfm.sort_values("revenue_12m", ascending=False)
    rfm.round(2).to_csv(TABLES / "rfm_summary.csv", index=False)

    # ---- Risk summary ---------------------------------------------------
    risk = (
        features.groupby("risk_tier")
        .agg(
            customers=("customer_id", "nunique"),
            revenue_12m=("monetary_12m", "sum"),
            avg_recency_days=("recency_days", "mean"),
            avg_orders_12m=("freq_12m", "mean"),
            avg_12m_value=("monetary_12m", "mean"),
            avg_risk_score=("risk_score", "mean"),
            revenue_at_risk=("revenue_at_risk", "sum"),
        )
        .reset_index()
    )
    risk["customer_share_pct"] = 100 * risk["customers"] / active_count
    risk["revenue_share_pct"] = 100 * risk["revenue_12m"] / active_revenue
    risk["tier_order"] = risk["risk_tier"].map({"High": 0, "Medium": 1, "Low": 2})
    risk = risk.sort_values("tier_order").drop(columns="tier_order")
    risk.round(2).to_csv(TABLES / "risk_summary.csv", index=False)

    at_risk = features.loc[features["at_risk_flag"]].sort_values("monetary_12m", ascending=False).copy()
    at_risk_out = at_risk[[
        "customer_id", "country", "rfm_segment", "risk_tier", "risk_score",
        "recency_days", "freq_12m", "monetary_12m", "aov_12m",
        "last_90d_revenue", "prior_90d_revenue", "revenue_change_90d_pct",
    ]].copy()
    at_risk_out.to_csv(TABLES / "at_risk_accounts.csv", index=False)

    # Risk by country (for the dashboard / follow-up)
    risk_country = (
        features.groupby("country")
        .agg(
            customers=("customer_id", "nunique"),
            revenue_12m=("monetary_12m", "sum"),
            at_risk_customers=("at_risk_flag", "sum"),
            revenue_at_risk=("revenue_at_risk", "sum"),
        )
        .reset_index()
    )
    risk_country["at_risk_revenue_share_pct"] = np.where(
        risk_country["revenue_12m"] > 0,
        100 * risk_country["revenue_at_risk"] / risk_country["revenue_12m"], 0,
    )
    risk_country = risk_country.sort_values("revenue_at_risk", ascending=False)
    risk_country.round(2).to_csv(TABLES / "risk_by_country.csv", index=False)

    # ---- Cohort retention ----------------------------------------------
    cohort_ret, cohort_sizes, avg_curve = build_cohorts(sales)
    cohort_ret.round(2).to_csv(TABLES / "cohort_retention.csv")
    cohort_sizes.to_csv(TABLES / "cohort_sizes.csv", index=False)
    avg_curve.round(2).to_csv(TABLES / "cohort_average_curve.csv", index=False)

    # ---- Backtest -------------------------------------------------------
    bt_features = score_customers(build_customer_features(sales, BACKTEST_AS_OF))
    bt = run_backtest(sales, bt_features)
    bt.round(2).to_csv(TABLES / "backtest_summary.csv", index=False)

    # ---- Charts ---------------------------------------------------------
    chart_monthly(monthly)
    chart_pareto(pareto, int(quality["unique_customers"]))
    chart_rfm(rfm)
    chart_cohorts(cohort_ret, avg_curve)
    chart_risk(risk)
    chart_backtest(bt)

    # ---- Key metrics ----------------------------------------------------
    cust_lifetime = pareto.sort_values("revenue_rank")
    def share_at(p):
        idx = max(1, int(round(len(cust_lifetime) * p / 100))) - 1
        return float(cust_lifetime.iloc[idx]["cumulative_revenue_share_pct"])

    total_customers = int(quality["unique_customers"])
    total_orders = int(quality["unique_customer_invoices"])
    total_revenue = float(quality["customer_sales_revenue_gbp"])
    aov = total_revenue / total_orders
    lifetime_orders = cust_lifetime["lifetime_orders"]
    repeat_rate = float(100 * (lifetime_orders >= 2).mean())

    peak = monthly.loc[monthly["revenue"].idxmax()]
    latest = monthly.iloc[-1]
    prev_year_same = monthly.loc[monthly["month"] == "2010-11"].iloc[0]
    yoy_nov = 100 * (latest["revenue"] / prev_year_same["revenue"] - 1)

    risk_total = float(features["revenue_at_risk"].sum())
    at_risk_count = int(features["at_risk_flag"].sum())
    at_risk_share_customers = 100 * at_risk_count / active_count
    at_risk_share_rev = 100 * risk_total / active_revenue

    risk_idx = risk.set_index("risk_tier")
    high = risk_idx.loc["High"]
    medium = risk_idx.loc["Medium"]
    low = risk_idx.loc["Low"]

    bt_idx = bt.set_index("risk_tier")
    at_risk_ret = float(bt_idx.loc["High", "retention_rate_pct"])
    medium_ret = float(bt_idx.loc["Medium", "retention_rate_pct"])
    healthy_ret = float(bt_idx.loc["Low", "retention_rate_pct"])

    top_segment = rfm.iloc[0]
    m1 = float(avg_curve.loc[avg_curve["month_since_first_purchase"] == 1, "avg_retention_pct"].iloc[0])
    m12 = float(avg_curve.loc[avg_curve["month_since_first_purchase"] == 12, "avg_retention_pct"].iloc[0])

    metrics = {
        "snapshot_date": SNAPSHOT_DATE,
        "last_complete_month": LAST_COMPLETE_MONTH,
        "data_quality": quality,
        "customer_base": {
            "identified_customers_total": total_customers,
            "identified_revenue_gbp": round(total_revenue, 2),
            "customer_orders": total_orders,
            "aov_gbp": round(aov, 2),
            "repeat_customer_rate_pct": round(repeat_rate, 1),
            "active_customers_12m": active_count,
            "active_revenue_12m_gbp": round(active_revenue, 2),
            "lapsed_customers_gt_365d": int(len(lapsed)),
            "lapsed_historic_revenue_gbp": round(lapsed_historic_revenue, 2),
        },
        "concentration": {
            "top_1pct_revenue_share_pct": round(share_at(1), 1),
            "top_5pct_revenue_share_pct": round(share_at(5), 1),
            "top_10pct_revenue_share_pct": round(share_at(10), 1),
            "top_20pct_revenue_share_pct": round(share_at(20), 1),
            "top_30pct_revenue_share_pct": round(share_at(30), 1),
        },
        "trend": {
            "peak_month": str(peak["month"]),
            "peak_revenue_gbp": round(float(peak["revenue"]), 2),
            "latest_complete_month": str(latest["month"]),
            "latest_revenue_gbp": round(float(latest["revenue"]), 2),
            "nov_2011_vs_nov_2010_growth_pct": round(float(yoy_nov), 1),
        },
        "rfm": {
            "top_segment": str(top_segment["rfm_segment"]),
            "top_segment_revenue_share_pct": round(float(top_segment["revenue_share_pct"]), 1),
            "top_segment_customer_share_pct": round(float(top_segment["customer_share_pct"]), 1),
        },
        "risk": {
            "at_risk_customers": at_risk_count,
            "at_risk_customer_share_pct": round(at_risk_share_customers, 1),
            "revenue_at_risk_gbp": round(risk_total, 2),
            "revenue_at_risk_share_pct": round(at_risk_share_rev, 1),
            "high_customers": int(high["customers"]),
            "high_revenue_gbp": round(float(high["revenue_12m"]), 2),
            "medium_customers": int(medium["customers"]),
            "medium_revenue_gbp": round(float(medium["revenue_12m"]), 2),
            "low_customers": int(low["customers"]),
            "low_revenue_gbp": round(float(low["revenue_12m"]), 2),
        },
        "backtest": {
            "as_of": BACKTEST_AS_OF,
            "high_risk_retention_90d_pct": round(float(at_risk_ret), 1),
            "medium_risk_retention_90d_pct": round(float(medium_ret), 1),
            "low_risk_retention_90d_pct": round(float(healthy_ret), 1),
            "retention_gap_pp": round(float(healthy_ret - at_risk_ret), 1),
            "retention_by_tier_pct": {k: round(float(v), 1) for k, v in bt_idx["retention_rate_pct"].items()},
            "avg_forward_90d_revenue_by_tier_gbp": {
                k: round(float(v), 2) for k, v in bt_idx["avg_forward_revenue_90d"].items()
            },
        },
        "cohort": {
            "month_1_avg_retention_pct": round(m1, 1),
            "month_12_avg_retention_pct": round(m12, 1),
        },
    }
    with open(OUTPUTS / "metrics.json", "w") as f:
        json.dump(metrics, f, indent=2)

    print(json.dumps(metrics, indent=2))
    print("\n--- RISK SUMMARY ---")
    print(risk.round(1).to_string(index=False))
    print("\n--- RFM SUMMARY ---")
    print(rfm.round(1).to_string(index=False))
    print("\n--- BACKTEST ---")
    print(bt.round(1).to_string(index=False))


if __name__ == "__main__":
    main()
