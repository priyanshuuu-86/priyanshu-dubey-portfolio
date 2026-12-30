"""Analysis layer for the Olist Fulfilment & Customer Experience Control Tower.

Run after etl.py:
    python src/etl.py
    python src/analysis.py
"""
from __future__ import annotations

import json
import warnings

import duckdb
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker as mtick
import numpy as np
import pandas as pd

from config import (
    DATA_PROCESSED,
    FIGURES,
    LAST_COMPLETE_MONTH,
    MIN_SELLER_ORDERS,
    OUTPUTS,
    REPEAT_MATURITY_CUTOFF,
    REPEAT_WINDOW_DAYS,
    SQL_DIR,
    TABLES,
)

warnings.filterwarnings("ignore")

# ---- Design system (shared with Project 01) ----------------------------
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

LATE_BUCKETS = ["On time / early", "1-3 days late", "4-7 days late", "8-14 days late", "15+ days late"]
BUCKET_COLORS = [TEAL, "#E9A23B", "#E9834A", CORAL, "#9E2A2B"]


# =====================================================================
# 1. SQL layer
# =====================================================================
def run_sql_layer() -> dict[str, pd.DataFrame]:
    con = duckdb.connect()
    for table in ["orders_enriched", "items_enriched"]:
        path = str(DATA_PROCESSED / f"{table}.parquet").replace("'", "''")
        con.execute(f"CREATE VIEW {table} AS SELECT * FROM read_parquet('{path}')")
    out = {}
    for name, path in {
        "monthly": "monthly_kpis.sql",
        "state": "state_performance.sql",
        "category": "category_performance.sql",
        "seller": "seller_scorecard.sql",
    }.items():
        df = con.execute((SQL_DIR / path).read_text()).df()
        df.to_csv(TABLES / f"{path.replace('.sql', '')}.csv", index=False)
        out[name] = df
    con.close()
    return out


# =====================================================================
# 2. Experience impact by lateness bucket
# =====================================================================
def build_review_by_lateness(delivered: pd.DataFrame) -> pd.DataFrame:
    d = delivered.copy()
    d["late_bucket"] = np.select(
        [
            d["late_days"] <= 0,
            d["late_days"] <= 3,
            d["late_days"] <= 7,
            d["late_days"] <= 14,
            d["late_days"] > 14,
        ],
        LATE_BUCKETS,
        default="Unknown",
    )
    d["late_bucket"] = pd.Categorical(d["late_bucket"], categories=LATE_BUCKETS, ordered=True)
    out = (
        d.groupby("late_bucket", observed=True)
        .agg(
            orders=("order_id", "size"),
            avg_review=("review_score", "mean"),
            one_star_share_pct=("review_score", lambda s: 100 * (s == 1).mean()),
            five_star_share_pct=("review_score", lambda s: 100 * (s == 5).mean()),
            avg_delivery_days=("delivery_days", "mean"),
            avg_late_days=("late_days", "mean"),
            avg_handoff_days=("handoff_days", "mean"),
            avg_transit_days=("transit_days", "mean"),
            avg_order_value=("payment_value", "mean"),
            gmv=("payment_value", "sum"),
        )
        .reset_index()
        .rename(columns={"late_bucket": "lateness_bucket"})
    )
    out["share_of_orders_pct"] = 100 * out["orders"] / out["orders"].sum()
    return out.round(2)


# =====================================================================
# 3. Handoff effect
# =====================================================================
def build_handoff_effect(delivered: pd.DataFrame) -> pd.DataFrame:
    d = delivered.dropna(subset=["handoff_late"]).copy()
    d["handoff_late"] = d["handoff_late"].astype(bool)
    out = (
        d.groupby("handoff_late")
        .agg(
            orders=("order_id", "size"),
            late_rate_pct=("is_late", lambda s: 100 * s.mean()),
            avg_delivery_days=("delivery_days", "mean"),
            avg_handoff_days=("handoff_days", "mean"),
            avg_transit_days=("transit_days", "mean"),
            avg_review=("review_score", "mean"),
        )
        .reset_index()
    )
    out["handoff_status"] = np.where(out["handoff_late"], "Handoff after seller deadline", "Handoff on time")
    out["share_of_orders_pct"] = 100 * out["orders"] / out["orders"].sum()
    return out[["handoff_status", "orders", "share_of_orders_pct", "late_rate_pct",
                "avg_delivery_days", "avg_handoff_days", "avg_transit_days", "avg_review"]].round(2)


# =====================================================================
# 4. Repeat purchase after the first delivery experience
# =====================================================================
def build_repeat_analysis(orders: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    delivered_all = orders.loc[
        orders["is_delivered"] & orders["order_delivered_customer_date"].notna()
    ].sort_values(["customer_unique_id", "order_purchase_timestamp"]).copy()

    first = delivered_all.groupby("customer_unique_id", as_index=False).head(1).copy()
    first["_first_idx"] = first.index

    later = delivered_all[["customer_unique_id", "order_id", "order_purchase_timestamp"]].rename(
        columns={"order_id": "later_order_id", "order_purchase_timestamp": "later_ts"}
    )
    pairs = first[["_first_idx", "customer_unique_id", "order_purchase_timestamp"]].merge(
        later, on="customer_unique_id", how="left"
    )
    window = pd.Timedelta(days=REPEAT_WINDOW_DAYS)
    pairs = pairs.loc[
        (pairs["later_ts"] > pairs["order_purchase_timestamp"])
        & (pairs["later_ts"] <= pairs["order_purchase_timestamp"] + window)
    ]
    repeat_idx = set(pairs["_first_idx"].unique())
    first["repeat_180"] = first["_first_idx"].isin(repeat_idx).astype(int)
    first["is_late_b"] = first["is_late"].astype(int)

    # Only first orders old enough to observe a full 180-day window.
    mature = first.loc[first["order_purchase_timestamp"] <= pd.Timestamp(REPEAT_MATURITY_CUTOFF)].copy()

    out = (
        mature.groupby("is_late_b")
        .agg(
            customers=("customer_unique_id", "nunique"),
            repeat_180=("repeat_180", "sum"),
            repeat_rate_180d_pct=("repeat_180", lambda s: 100 * s.mean()),
            avg_review=("review_score", "mean"),
            avg_first_order_value=("payment_value", "mean"),
            one_star_share_pct=("review_score", lambda s: 100 * (s == 1).mean()),
        )
        .reset_index()
    )
    out["first_order_delivery"] = np.where(out["is_late_b"] == 1, "Late", "On time")
    out = out[["first_order_delivery", "customers", "repeat_180", "repeat_rate_180d_pct",
               "avg_review", "one_star_share_pct", "avg_first_order_value"]]
    summary = {
        "maturity_cutoff": REPEAT_MATURITY_CUTOFF[:10],
        "window_days": REPEAT_WINDOW_DAYS,
        "mature_first_orders": int(len(mature)),
        "overall_repeat_rate_180d_pct": round(float(100 * mature["repeat_180"].mean()), 2),
        "repeat_rate_on_time_pct": round(float(out.loc[out["first_order_delivery"] == "On time", "repeat_rate_180d_pct"].iloc[0]), 2),
        "repeat_rate_late_pct": round(float(out.loc[out["first_order_delivery"] == "Late", "repeat_rate_180d_pct"].iloc[0]), 2),
        "avg_review_on_time": round(float(out.loc[out["first_order_delivery"] == "On time", "avg_review"].iloc[0]), 2),
        "avg_review_late": round(float(out.loc[out["first_order_delivery"] == "Late", "avg_review"].iloc[0]), 2),
    }
    summary["repeat_gap_pp"] = round(summary["repeat_rate_on_time_pct"] - summary["repeat_rate_late_pct"], 2)
    return out.round(2), summary


# =====================================================================
# 5. Figures
# =====================================================================
def chart_monthly(monthly: pd.DataFrame):
    m = monthly.reset_index(drop=True)
    x = np.arange(len(m))
    labels = [pd.Period(s).strftime("%b\n%y") for s in m["month"]]

    fig, (ax1, ax2) = plt.subplots(
        2, 1, figsize=(11.5, 7.2), sharex=True, gridspec_kw={"height_ratios": [1.25, 1]}
    )
    ax1.bar(x, m["delivered_orders"] / 1000, color=AQUA, alpha=0.75, width=0.72, label="Delivered orders (k)")
    ax1.set_ylabel("Delivered orders ('000)")
    ax1.set_ylim(0, m["delivered_orders"].max() / 1000 * 1.25)
    ax1.grid(axis="y", color=GRID, lw=0.8)
    ax1.set_axisbelow(True)

    ax1b = ax1.twinx()
    ax1b.plot(x, m["late_rate_pct"], color=CORAL, lw=2.6, marker="o", ms=5, label="Late-delivery rate (% of delivered)")
    ax1b.set_ylabel("Late-delivery rate (%)", color=CORAL)
    ax1b.tick_params(axis="y", colors=CORAL)
    ax1b.spines["right"].set_visible(True)
    ax1b.spines["right"].set_color("#D7DEE5")
    ax1b.set_ylim(0, max(22, m["late_rate_pct"].max() * 1.35))
    ax1b.yaxis.set_major_formatter(mtick.PercentFormatter())

    peak_i = int(m["late_rate_pct"].idxmax())
    best_i = int(m["late_rate_pct"].idxmin())
    ax1b.annotate(
        f"Peak: {m.loc[peak_i, 'late_rate_pct']:.1f}% late\n({pd.Period(m.loc[peak_i, 'month']).strftime('%b %Y')})",
        xy=(peak_i, m.loc[peak_i, "late_rate_pct"]), xytext=(peak_i - 4.4, m["late_rate_pct"].max() * 1.05),
        fontsize=8.5, color=CORAL, fontweight="bold",
        arrowprops=dict(arrowstyle="-", color=CORAL, lw=0.8),
    )
    ax1b.annotate(
        f"{m.loc[best_i, 'late_rate_pct']:.1f}% late\n({pd.Period(m.loc[best_i, 'month']).strftime('%b %Y')})",
        xy=(best_i, m.loc[best_i, "late_rate_pct"]), xytext=(best_i - 2.0, m.loc[best_i, "late_rate_pct"] + 8.5),
        fontsize=8.5, color=TEAL, fontweight="bold",
        arrowprops=dict(arrowstyle="-", color=TEAL, lw=0.8),
    )

    h1, l1 = ax1.get_legend_handles_labels()
    h2, l2 = ax1b.get_legend_handles_labels()
    ax1.legend(h1 + h2, l1 + l2, loc="upper left", frameon=False, fontsize=8.8, ncol=2)

    ax2.plot(x, m["avg_review"], color=TEAL, lw=2.6, marker="o", ms=5, label="Average review score (left)")
    ax2.set_ylim(3.4, 4.6)
    ax2.set_ylabel("Avg review (1–5)", color=TEAL)
    ax2.tick_params(axis="y", colors=TEAL)
    ax2.grid(axis="y", color=GRID, lw=0.8)
    ax2.set_axisbelow(True)

    ax2b = ax2.twinx()
    ax2b.plot(x, m["avg_delivery_days"], color=AMBER, lw=2.2, ls="--", marker="s", ms=4, label="Avg delivery days (right)")
    ax2b.set_ylabel("Avg delivery days", color="#B77D14")
    ax2b.tick_params(axis="y", colors="#B77D14")
    ax2b.spines["right"].set_visible(True)
    ax2b.spines["right"].set_color("#D7DEE5")
    ax2b.set_ylim(0, max(m["avg_delivery_days"]) * 1.45)

    h1, l1 = ax2.get_legend_handles_labels()
    h2, l2 = ax2b.get_legend_handles_labels()
    ax2.legend(h1 + h2, l1 + l2, loc="upper right", frameon=False, fontsize=8.8, ncol=2)

    ax2.set_xticks(x)
    ax2.set_xticklabels(labels, fontsize=8.5)

    fig.suptitle("Late deliveries spiked in early 2018 — and dragged satisfaction down with them",
                 x=0.012, ha="left", fontsize=13.5, fontweight="bold", color=NAVY)
    fig.text(0.012, 0.93, "Delivered orders, late-delivery rate, average review score and delivery days by purchase month · Jan 2017 – Aug 2018",
             fontsize=9.3, color=SLATE)
    fig.tight_layout(rect=[0, 0, 1, 0.915])
    fig.savefig(FIGURES / "01_monthly_orders_late_rate.png", bbox_inches="tight")
    plt.close(fig)


def chart_review_by_lateness(bucket: pd.DataFrame):
    b = bucket.copy()
    x = np.arange(len(b))
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.6))
    colors = BUCKET_COLORS[: len(b)]

    bars = axes[0].bar(x, b["avg_review"], color=colors, width=0.66)
    for bar, v in zip(bars, b["avg_review"]):
        axes[0].text(bar.get_x() + bar.get_width() / 2, v + 0.08, f"{v:.2f}", ha="center", fontsize=9.5, color=NAVY, fontweight="bold")
    axes[0].set_ylim(0, 5.2)
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(b["lateness_bucket"], rotation=18, ha="right", fontsize=8.6)
    axes[0].set_ylabel("Average review score (1–5)")
    axes[0].set_title("Average review score by lateness", loc="left")
    axes[0].grid(axis="y", color=GRID, lw=0.8)
    axes[0].set_axisbelow(True)

    bars = axes[1].bar(x, b["one_star_share_pct"], color=colors, width=0.66)
    for bar, v in zip(bars, b["one_star_share_pct"]):
        axes[1].text(bar.get_x() + bar.get_width() / 2, v + 1.5, f"{v:.0f}%", ha="center", fontsize=9.5, color=NAVY, fontweight="bold")
    axes[1].set_ylim(0, max(80, b["one_star_share_pct"].max() * 1.22))
    axes[1].set_xticks(x)
    axes[1].set_xticklabels(b["lateness_bucket"], rotation=18, ha="right", fontsize=8.6)
    axes[1].set_ylabel("Share of orders rated 1 star (%)")
    axes[1].yaxis.set_major_formatter(mtick.PercentFormatter())
    axes[1].set_title("Share of 1-star reviews by lateness", loc="left")
    axes[1].grid(axis="y", color=GRID, lw=0.8)
    axes[1].set_axisbelow(True)

    fig.suptitle("A late delivery is the biggest driver of bad reviews — even 1–3 days late hurts",
                 x=0.012, ha="left", fontsize=13.2, fontweight="bold", color=NAVY)
    fig.text(0.012, 0.915, "Delivered orders with a review, split by days past the promised delivery date · 96,470 orders",
             fontsize=9.3, color=SLATE)
    fig.tight_layout(rect=[0, 0, 1, 0.895])
    fig.savefig(FIGURES / "02_review_by_lateness.png", bbox_inches="tight")
    plt.close(fig)


def chart_handoff(handoff: pd.DataFrame, bucket: pd.DataFrame):
    h = handoff.copy()
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.4))

    order_h = ["Handoff on time", "Handoff after seller deadline"]
    h = h.set_index("handoff_status").reindex(order_h).reset_index()
    colors = [TEAL, CORAL]
    bars = axes[0].bar(["Handoff on time", "Handoff after\ndeadline"], h["late_rate_pct"], color=colors, width=0.56)
    for bar, v, n in zip(bars, h["late_rate_pct"], h["orders"]):
        axes[0].text(bar.get_x() + bar.get_width() / 2, v + 0.7, f"{v:.1f}% late\n({n:,} orders)", ha="center", fontsize=9, color=NAVY, fontweight="bold")
    axes[0].set_ylim(0, max(26, h["late_rate_pct"].max() * 1.35))
    axes[0].set_ylabel("Orders delivered after the promised date (%)")
    axes[0].yaxis.set_major_formatter(mtick.PercentFormatter())
    axes[0].set_title("Late-delivery rate by seller handoff timeliness", loc="left")
    axes[0].grid(axis="y", color=GRID, lw=0.8)
    axes[0].set_axisbelow(True)

    # Day decomposition for orders delivered late vs on time (volume-weighted over lateness buckets)
    d = bucket.set_index("lateness_bucket")
    on = d.loc["On time / early"]
    late_b = d.loc[d.index != "On time / early"]
    late_handoff = float(np.average(late_b["avg_handoff_days"], weights=late_b["orders"]))
    late_transit = float(np.average(late_b["avg_transit_days"], weights=late_b["orders"]))

    xx = np.arange(2)
    w = 0.34
    on_vals = [float(on["avg_handoff_days"]), float(on["avg_transit_days"])]
    late_vals = [late_handoff, late_transit]
    axes[1].bar(xx - w / 2, on_vals, width=w, color=TEAL, label="Delivered on time")
    axes[1].bar(xx + w / 2, late_vals, width=w, color=CORAL, label="Delivered late")
    for i, (a, b_) in enumerate(zip(on_vals, late_vals)):
        axes[1].text(i - w / 2, a + 0.6, f"{a:.1f}d", ha="center", fontsize=8.8, color=NAVY)
        axes[1].text(i + w / 2, b_ + 0.6, f"{b_:.1f}d", ha="center", fontsize=8.8, color=NAVY, fontweight="bold")
    axes[1].set_xticks(xx)
    axes[1].set_xticklabels(["Seller handoff\n(approved → carrier)", "Carrier transit\n(carrier → customer)"], fontsize=8.8)
    axes[1].set_ylabel("Average days")
    axes[1].set_ylim(0, max(late_vals) * 1.24)
    axes[1].set_title("Where late orders lose time", loc="left")
    axes[1].legend(frameon=False, fontsize=8.5, loc="upper left")
    axes[1].grid(axis="y", color=GRID, lw=0.8)
    axes[1].set_axisbelow(True)

    fig.suptitle("Late seller handoffs are a major lever — transit time is where late orders really lose days",
                 x=0.012, ha="left", fontsize=12.8, fontweight="bold", color=NAVY)
    fig.text(0.012, 0.912, "Left: delivered orders by whether the seller handed the parcel to the carrier after the shipping deadline · Right: average days by stage",
             fontsize=9.0, color=SLATE)
    fig.tight_layout(rect=[0, 0, 1, 0.89])
    fig.savefig(FIGURES / "03_handoff_effect.png", bbox_inches="tight")
    plt.close(fig)


def chart_states(state: pd.DataFrame, overall_late: float):
    s = state.loc[state["delivered_orders"] >= 300].sort_values("late_rate_pct", ascending=True)
    top = s.tail(15).copy()
    fig, ax = plt.subplots(figsize=(9.6, 5.4))
    colors = plt.cm.YlOrRd(np.clip((top["late_rate_pct"] - 8) / 16, 0.15, 0.9))[:, :3]
    bars = ax.barh(top["state"], top["late_rate_pct"], color=colors, height=0.7)
    for bar, (_, row) in zip(bars, top.iterrows()):
        ax.text(bar.get_width() + 0.35, bar.get_y() + bar.get_height() / 2,
                f"{row['late_rate_pct']:.1f}%  ·  {int(row['delivered_orders']):,} orders",
                va="center", fontsize=8.5, color=NAVY)
    ax.axvline(overall_late, color=SLATE, ls="--", lw=1.1)
    ax.text(overall_late + 0.25, -0.9, f"National avg {overall_late:.1f}%", fontsize=8.5, color=SLATE)
    ax.set_xlim(0, max(top["late_rate_pct"]) * 1.42)
    ax.set_xlabel("Delivered orders arriving after the promised date (%)")
    ax.set_title("North and Northeast states carry the highest late-delivery rates", loc="left", pad=30)
    ax.text(0, 1.015, "15 worst states with ≥300 delivered orders · Dec 2016 – Oct 2018",
            transform=ax.transAxes, fontsize=9.3, color=SLATE)
    ax.xaxis.set_major_formatter(mtick.PercentFormatter())
    ax.grid(axis="x", color=GRID, lw=0.8)
    ax.set_axisbelow(True)
    fig.tight_layout()
    fig.savefig(FIGURES / "04_state_late_rate.png", bbox_inches="tight")
    plt.close(fig)


def chart_categories(category: pd.DataFrame, overall_late: float, overall_review: float):
    c = category.loc[category["delivered_orders"] >= 300].copy()
    fig, ax = plt.subplots(figsize=(10.4, 6.0))
    scatter = ax.scatter(
        c["late_rate_pct"], c["avg_review"], s=c["delivered_orders"] / 6,
        c=c["late_rate_pct"], cmap="YlOrRd", alpha=0.85, edgecolors="white", linewidths=1.2,
    )
    ax.axvline(overall_late, color=SLATE, ls="--", lw=1.0)
    ax.axhline(overall_review, color=SLATE, ls="--", lw=1.0)
    ax.set_xlabel("Late-delivery rate (%)")
    ax.set_ylabel("Average review score (1–5)")
    ax.set_xlim(c["late_rate_pct"].min() - 0.6, c["late_rate_pct"].max() + 1.0)
    ax.set_ylim(c["avg_review"].min() - 0.15, c["avg_review"].max() + 0.15)

    highlight = [
        "office_furniture", "baby", "electronics", "bed_bath_table", "health_beauty",
        "furniture_decor", "sports_leisure", "computers_accessories", "watches_gifts", "audio",
    ]
    label_pos = {
        "office_furniture": (10, 10), "baby": (8, -16), "electronics": (8, 8),
        "bed_bath_table": (-70, -22), "health_beauty": (8, 8), "furniture_decor": (8, -14),
        "sports_leisure": (8, 8), "computers_accessories": (-20, -22), "watches_gifts": (-60, 12),
    }
    for _, row in c.iterrows():
        name = row["category"]
        if name in highlight:
            dx, dy = label_pos.get(name, (8, 8))
            ax.annotate(name.replace("_", " "), xy=(row["late_rate_pct"], row["avg_review"]),
                        xytext=(dx, dy), textcoords="offset points", fontsize=8.2, color=NAVY,
                        arrowprops=dict(arrowstyle="-", color=SLATE, lw=0.6))
    ax.text(overall_late + 0.1, ax.get_ylim()[1] - 0.05, f"Avg late rate {overall_late:.1f}%", fontsize=8.2, color=SLATE)
    ax.text(ax.get_xlim()[1] - 2.5, overall_review + 0.025, f"Avg review {overall_review:.2f}", fontsize=8.2, color=SLATE)

    handles = [
        plt.scatter([], [], s=n / 6, color="#CBD5E1", edgecolors="white")
        for n in [500, 2000, 6000, 9000]
    ]
    ax.legend(handles, ["500", "2,000", "6,000", "9,000 orders"], title="Bubble size", frameon=False,
              loc="lower left", fontsize=8, title_fontsize=8.2, labelspacing=1.2)

    ax.set_title("Late delivery and low reviews travel together across categories", loc="left", pad=30)
    ax.text(0, 1.015, "Categories with ≥300 delivered orders · bubble size = delivered orders",
            transform=ax.transAxes, fontsize=9.3, color=SLATE)
    ax.grid(color=GRID, lw=0.7)
    ax.set_axisbelow(True)
    fig.tight_layout()
    fig.savefig(FIGURES / "05_category_performance.png", bbox_inches="tight")
    plt.close(fig)


def chart_sellers(seller: pd.DataFrame, overall_late: float):
    s = seller.loc[seller["orders"] >= MIN_SELLER_ORDERS].copy()
    fig, ax = plt.subplots(figsize=(10.4, 6.0))
    sc = ax.scatter(
        s["handoff_late_rate_pct"], s["late_rate_pct"], s=s["orders"] / 4,
        c=s["late_rate_pct"], cmap="YlOrRd", alpha=0.8, edgecolors="white", linewidths=0.8,
    )
    ax.plot([0, 36], [0, 36], color=SLATE, ls=":", lw=1.0)
    ax.text(25.5, 27.5, "Late handoff = late delivery", fontsize=8, color=SLATE, rotation=38)
    ax.axhline(overall_late, color=SLATE, ls="--", lw=1.0)
    ax.text(45, overall_late + 0.7, f"Overall late rate {overall_late:.1f}%", fontsize=8.2, color=SLATE)
    ax.set_xlim(-1, 85)
    ax.set_ylim(-1, 36)
    ax.set_xlabel("Share of seller's orders handed to carrier after deadline (%)")
    ax.set_ylabel("Share of seller's orders delivered late (%)")
    ax.xaxis.set_major_formatter(mtick.PercentFormatter())
    ax.yaxis.set_major_formatter(mtick.PercentFormatter())

    # Annotate the worst high-volume sellers (>=50 orders), with staggered labels.
    big_late = s.loc[s["orders"] >= 50].sort_values("late_rate_pct", ascending=False).head(6)
    offsets = [(8, 8), (8, -14), (8, 8), (8, -14), (8, 8), (8, -14)]
    for (_, row), (dx, dy) in zip(big_late.iterrows(), offsets):
        ax.annotate(
            f"{row['seller_id'][:6]}… ({int(row['orders'])} orders)",
            xy=(row["handoff_late_rate_pct"], row["late_rate_pct"]),
            xytext=(dx, dy), textcoords="offset points", fontsize=7.6, color=NAVY,
        )
    biggest = s.sort_values("orders", ascending=False).iloc[0]
    ax.annotate(
        f"Largest seller: {int(biggest['orders']):,} orders, {biggest['late_rate_pct']:.1f}% late",
        xy=(biggest["handoff_late_rate_pct"], biggest["late_rate_pct"]),
        xytext=(10, 22), textcoords="offset points", fontsize=7.8, color=TEAL, fontweight="bold",
        arrowprops=dict(arrowstyle="-", color=TEAL, lw=0.8),
    )

    ax.set_title("Sellers with late handoffs also have the worst late-delivery rates", loc="left", pad=30)
    ax.text(0, 1.015, f"{len(s)} sellers with ≥{MIN_SELLER_ORDERS} delivered orders · bubble size = order volume · red = higher late rate",
            transform=ax.transAxes, fontsize=9.3, color=SLATE)
    ax.grid(color=GRID, lw=0.7)
    ax.set_axisbelow(True)
    fig.tight_layout()
    fig.savefig(FIGURES / "06_seller_scorecard.png", bbox_inches="tight")
    plt.close(fig)


# =====================================================================
# 6. Main
# =====================================================================
def main():
    FIGURES.mkdir(parents=True, exist_ok=True)
    TABLES.mkdir(parents=True, exist_ok=True)

    quality = json.loads((DATA_PROCESSED / "data_quality.json").read_text())
    orders = pd.read_parquet(DATA_PROCESSED / "orders_enriched.parquet")

    sql_out = run_sql_layer()
    monthly, state, category, seller = (
        sql_out["monthly"], sql_out["state"], sql_out["category"], sql_out["seller"]
    )

    delivered = orders.loc[
        orders["is_delivered"]
        & orders["order_delivered_customer_date"].notna()
        & orders["order_estimated_delivery_date"].notna()
    ].copy()
    delivered["is_late_b"] = delivered["is_late"].astype(int)

    bucket = build_review_by_lateness(delivered)
    bucket.to_csv(TABLES / "review_by_lateness.csv", index=False)

    handoff = build_handoff_effect(delivered)
    handoff.to_csv(TABLES / "handoff_effect.csv", index=False)

    repeat, repeat_summary = build_repeat_analysis(orders)
    repeat.to_csv(TABLES / "repeat_analysis.csv", index=False)

    # ---- Headline metrics ------------------------------------------------
    total_orders = int(len(orders))
    delivered_orders = int(len(delivered))
    late_orders = int(delivered["is_late_b"].sum())
    late_rate = 100 * late_orders / delivered_orders
    on_time_rate = 100 - late_rate

    gmv_all = float(orders["payment_value"].sum())
    gmv_delivered = float(delivered["payment_value"].sum())
    aov = float(gmv_delivered / delivered_orders)
    cancel_mask = orders["order_status"].isin(["canceled", "unavailable"])
    cancel_count = int(cancel_mask.sum())
    cancel_rate = 100 * cancel_count / total_orders

    avg_review_all = float(delivered["review_score"].mean())
    on_time = delivered.loc[delivered["is_late_b"] == 0]
    late = delivered.loc[delivered["is_late_b"] == 1]
    review_on_time = float(on_time["review_score"].mean())
    review_late = float(late["review_score"].mean())
    one_star_late = float(100 * (late["review_score"] == 1).mean())
    one_star_on_time = float(100 * (on_time["review_score"] == 1).mean())
    five_star_late = float(100 * (late["review_score"] == 5).mean())
    five_star_on_time = float(100 * (on_time["review_score"] == 5).mean())

    total_one_star = int((delivered["review_score"] == 1).sum())
    late_one_star = int((late["review_score"] == 1).sum())
    late_share_of_one_star = 100 * late_one_star / total_one_star

    h = handoff.set_index("handoff_status")
    handoff_on_time_late_rate = float(h.loc["Handoff on time", "late_rate_pct"])
    handoff_late_late_rate = float(h.loc["Handoff after seller deadline", "late_rate_pct"])
    late_orders_with_late_handoff = float(
        100 * handoff.loc[handoff["handoff_status"] == "Handoff after seller deadline", "orders"].iloc[0]
        * handoff_late_late_rate / 100 / late_orders
    )

    peak_month_row = monthly.loc[monthly["late_rate_pct"].idxmax()]
    best_month_row = monthly.loc[monthly["late_rate_pct"].idxmin()]
    worst_month_review_row = monthly.loc[monthly["avg_review"].idxmin()]

    big_states = state.loc[state["delivered_orders"] >= 300].sort_values("late_rate_pct", ascending=False)
    worst_state_row = big_states.iloc[0]
    rj_row = state.loc[state["state"] == "RJ"].iloc[0]
    sp_row = state.loc[state["state"] == "SP"].iloc[0]

    cat_ge300 = category.loc[category["delivered_orders"] >= 300].sort_values("late_rate_pct", ascending=False)
    worst_cat_row = cat_ge300.iloc[0]
    major_cat_row = category.loc[category["delivered_orders"] >= 500].sort_values("late_rate_pct", ascending=False).iloc[0]
    low_review_cat = category.loc[category["delivered_orders"] >= 300].sort_values("avg_review", ascending=True).iloc[0]

    sellers_ge_min = seller.loc[seller["orders"] >= MIN_SELLER_ORDERS].copy()
    worst_seller_row = sellers_ge_min.loc[sellers_ge_min["orders"] >= 50].sort_values("late_rate_pct", ascending=False).iloc[0]

    metrics = {
        "snapshot_note": "Full Olist dataset (Sep 2016 – Oct 2018); trend window uses complete months Jan 2017 – Aug 2018",
        "data_quality": quality,
        "totals": {
            "orders": total_orders,
            "delivered_orders": delivered_orders,
            "late_orders": late_orders,
            "cancelled_or_unavailable": cancel_count,
            "cancel_or_unavailable_rate_pct": round(cancel_rate, 2),
            "gmv_all_orders": round(gmv_all, 2),
            "gmv_delivered": round(gmv_delivered, 2),
            "avg_order_value_delivered": round(aov, 2),
            "avg_review_all_delivered": round(avg_review_all, 2),
        },
        "delivery": {
            "late_orders": late_orders,
            "late_rate_pct": round(late_rate, 2),
            "on_time_rate_pct": round(on_time_rate, 2),
            "avg_delivery_days": round(float(delivered["delivery_days"].mean()), 2),
            "avg_promised_days": round(float(delivered["estimate_days"].mean()), 2),
            "avg_handoff_days": round(float(delivered["handoff_days"].mean()), 2),
            "avg_transit_days": round(float(delivered["transit_days"].mean()), 2),
            "late_avg_delivery_days": round(float(late["delivery_days"].mean()), 2),
            "on_time_avg_delivery_days": round(float(on_time["delivery_days"].mean()), 2),
            "avg_days_late_when_late": round(float(late["late_days"].mean()), 2),
            "handoff_late_rate_pct": round(float(100 * delivered["handoff_late"].mean()), 2),
        },
        "experience": {
            "avg_review_on_time": round(review_on_time, 2),
            "avg_review_late": round(review_late, 2),
            "review_gap": round(review_on_time - review_late, 2),
            "one_star_share_on_time_pct": round(one_star_on_time, 2),
            "one_star_share_late_pct": round(one_star_late, 2),
            "five_star_share_on_time_pct": round(five_star_on_time, 2),
            "five_star_share_late_pct": round(five_star_late, 2),
            "late_share_of_all_one_star_reviews_pct": round(late_share_of_one_star, 1),
            "total_one_star_reviews": total_one_star,
            "one_star_reviews_from_late_orders": late_one_star,
            "late_orders_share_of_delivered_pct": round(late_rate, 2),
            "avg_review_by_late_bucket": {
                row["lateness_bucket"]: round(float(row["avg_review"]), 2) for _, row in bucket.iterrows()
            },
            "one_star_share_by_late_bucket_pct": {
                row["lateness_bucket"]: round(float(row["one_star_share_pct"]), 1) for _, row in bucket.iterrows()
            },
        },
        "handoff": {
            "handoff_on_time_late_rate_pct": round(handoff_on_time_late_rate, 2),
            "handoff_late_late_rate_pct": round(handoff_late_late_rate, 2),
            "late_orders_with_late_handoff_share_pct": round(late_orders_with_late_handoff, 1),
            "orders_with_late_handoff": int(h.loc["Handoff after seller deadline", "orders"]),
        },
        "monthly": {
            "first_month": str(monthly["month"].iloc[0]),
            "last_month": str(monthly["month"].iloc[-1]),
            "peak_late_rate_month": str(peak_month_row["month"]),
            "peak_late_rate_pct": float(peak_month_row["late_rate_pct"]),
            "peak_late_month_orders": int(peak_month_row["orders"]),
            "best_late_rate_month": str(best_month_row["month"]),
            "best_late_rate_pct": float(best_month_row["late_rate_pct"]),
            "worst_review_month": str(worst_month_review_row["month"]),
            "worst_review_month_avg": float(worst_month_review_row["avg_review"]),
        },
        "repeat": repeat_summary,
        "states": {
            "worst_late_state": str(worst_state_row["state"]),
            "worst_late_state_late_rate_pct": float(worst_state_row["late_rate_pct"]),
            "worst_late_state_orders": int(worst_state_row["delivered_orders"]),
            "rj_late_rate_pct": float(rj_row["late_rate_pct"]),
            "rj_delivered_orders": int(rj_row["delivered_orders"]),
            "sp_late_rate_pct": float(sp_row["late_rate_pct"]),
            "sp_delivered_orders": int(sp_row["delivered_orders"]),
        },
        "categories": {
            "worst_late_category": str(worst_cat_row["category"]),
            "worst_late_category_late_rate_pct": float(worst_cat_row["late_rate_pct"]),
            "worst_late_category_orders": int(worst_cat_row["delivered_orders"]),
            "worst_late_major_category": str(major_cat_row["category"]),
            "worst_late_major_category_late_rate_pct": float(major_cat_row["late_rate_pct"]),
            "worst_late_major_category_orders": int(major_cat_row["delivered_orders"]),
            "lowest_review_category": str(low_review_cat["category"]),
            "lowest_review_category_avg_review": float(low_review_cat["avg_review"]),
            "lowest_review_category_orders": int(low_review_cat["delivered_orders"]),
        },
        "sellers": {
            "sellers_total": int(len(seller)),
            "sellers_ge_min_orders": int(len(sellers_ge_min)),
            "min_orders_threshold": MIN_SELLER_ORDERS,
            "worst_seller_id": str(worst_seller_row["seller_id"]),
            "worst_seller_late_rate_pct": float(worst_seller_row["late_rate_pct"]),
            "worst_seller_orders": int(worst_seller_row["orders"]),
            "worst_seller_review": float(worst_seller_row["avg_review"]),
        },
    }
    with open(OUTPUTS / "metrics.json", "w") as f:
        json.dump(metrics, f, indent=2)

    # ---- Charts -----------------------------------------------------------
    chart_monthly(monthly)
    chart_review_by_lateness(bucket)
    chart_handoff(handoff, bucket)
    chart_states(state, late_rate)
    chart_categories(category, late_rate, avg_review_all)
    chart_sellers(seller, late_rate)

    print(json.dumps({k: metrics[k] for k in ["totals", "delivery", "experience", "handoff", "repeat", "states", "categories", "sellers"]}, indent=2))
    print("\n--- LATE BUCKETS ---")
    print(bucket.to_string(index=False))
    print("\n--- HANDOFF ---")
    print(handoff.to_string(index=False))
    print("\n--- MONTHLY ---")
    print(monthly[["month", "orders", "late_rate_pct", "avg_delivery_days", "avg_review"]].to_string(index=False))
    print("\n--- SELLERS ---")
    print(seller.head(5)[["seller_id", "seller_state", "orders", "gmv", "late_rate_pct", "handoff_late_rate_pct", "avg_review"]].to_string(index=False))


if __name__ == "__main__":
    main()
