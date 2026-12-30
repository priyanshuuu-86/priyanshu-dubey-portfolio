"""Interactive dashboard — Olist Fulfilment & Customer Experience Control Tower.

Run from the project folder:
    streamlit run dashboard/app.py
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
TABLES = ROOT / "outputs" / "tables"
METRICS_PATH = ROOT / "outputs" / "metrics.json"

NAVY = "#12263A"
TEAL = "#0E7C86"
AQUA = "#5FB7B2"
CORAL = "#D95D39"
AMBER = "#E9A23B"
SLATE = "#64748B"
GRID = "#E2E8F0"
BUCKETS = ["On time / early", "1-3 days late", "4-7 days late", "8-14 days late", "15+ days late"]
BUCKET_COLORS = ["#0E7C86", "#E9A23B", "#E9834A", "#D95D39", "#9E2A2B"]

st.set_page_config(
    page_title="Fulfilment Control Tower | Priyanshu Dubey",
    page_icon="🚚",
    layout="wide",
    initial_sidebar_state="expanded",
)

# =====================================================================
# Styling
# =====================================================================
st.markdown(
    """
<style>
    .stApp { background: #F6F8FB; }
    section[data-testid="stSidebar"] { background: #FFFFFF; border-right: 1px solid #E2E8F0; }
    .block-container { padding-top: 2rem; padding-bottom: 3rem; max-width: 1320px; }
    h1, h2, h3 { color: #12263A !important; letter-spacing: -0.02em; }
    .hero-title { font-size: 2.15rem; line-height: 1.12; font-weight: 800; color: #12263A; margin-bottom: .35rem; letter-spacing: -0.03em; }
    .hero-sub { font-size: 1.0rem; color: #64748B; max-width: 920px; margin-bottom: 1.25rem; line-height: 1.55; }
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
    .small-muted { color: #64748B; font-size: .84rem; }
    @media (max-width: 900px) { .kpi-grid { grid-template-columns: repeat(2, minmax(0, 1fr)); } }
</style>
""",
    unsafe_allow_html=True,
)


# =====================================================================
# Data
# =====================================================================
@st.cache_data
def load_data():
    with open(METRICS_PATH) as f:
        metrics = json.load(f)
    monthly = pd.read_csv(TABLES / "monthly_kpis.csv")
    monthly["month_dt"] = pd.to_datetime(monthly["month"] + "-01")
    return {
        "metrics": metrics,
        "monthly": monthly,
        "bucket": pd.read_csv(TABLES / "review_by_lateness.csv"),
        "handoff": pd.read_csv(TABLES / "handoff_effect.csv"),
        "repeat": pd.read_csv(TABLES / "repeat_analysis.csv"),
        "state": pd.read_csv(TABLES / "state_performance.csv"),
        "category": pd.read_csv(TABLES / "category_performance.csv"),
        "seller": pd.read_csv(TABLES / "seller_scorecard.csv"),
    }


D = load_data()
M = D["metrics"]

PLOT_LAYOUT = dict(
    paper_bgcolor="rgba(0,0,0,0)",
    plot_bgcolor="rgba(0,0,0,0)",
    font=dict(family="system-ui, -apple-system, Segoe UI, sans-serif", color=SLATE, size=12),
    margin=dict(l=10, r=10, t=46, b=10),
    hoverlabel=dict(bgcolor="white", font_size=12, font_family="system-ui"),
    legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="left", x=0),
)


def kpi(label: str, value: str, note: str = "", danger: bool = False):
    cls = "kpi-card kpi-danger" if danger else "kpi-card"
    st.markdown(
        f'<div class="{cls}"><div class="kpi-label">{label}</div>'
        f'<div class="kpi-value">{value}</div>'
        f'<div class="kpi-note">{note}</div></div>',
        unsafe_allow_html=True,
    )


def insight(text: str, danger: bool = False):
    st.markdown(f'<div class="insight-box {"warn-box" if danger else ""}">{text}</div>', unsafe_allow_html=True)


# =====================================================================
# Sidebar
# =====================================================================
with st.sidebar:
    st.markdown("## 🚚 Fulfilment Control Tower")
    st.caption("Project 02 · Data Analyst portfolio")
    st.markdown(
        '<span class="pill pill-teal">SQL</span>'
        '<span class="pill pill-amber">Python</span>'
        '<span class="pill pill-coral">Streamlit</span>',
        unsafe_allow_html=True,
    )
    st.markdown("---")
    page = st.radio(
        "Navigate",
        ["Overview", "Delivery & SLA", "Experience Impact", "Geography & Categories", "Seller Scorecard", "Methodology"],
        label_visibility="collapsed",
    )
    st.markdown("---")
    st.markdown(
        f"**Dataset**  \nOlist Brazilian E-Commerce  \n\n"
        f"**Orders**  \n{M['totals']['orders']:,}  \n\n"
        f"**Delivered analysed**  \n{M['totals']['delivered_orders']:,}  \n\n"
        f"**Trend window**  \nJan 2017 – Aug 2018  \n\n"
        f"**GMV (all orders)**  \nR$ {M['totals']['gmv_all_orders']/1e6:.2f}M"
    )
    st.caption("Built by Priyanshu Dubey · Data Analyst / Data Scientist")


# =====================================================================
# Page 1 — Overview
# =====================================================================
if page == "Overview":
    st.markdown('<div class="hero-title">Fulfilment & Customer Experience Control Tower</div>', unsafe_allow_html=True)
    st.markdown(
        '<div class="hero-sub">Where deliveries break down, what that does to customer reviews, and which states, '
        "categories and sellers an operations team should fix first. Built on 99,441 orders from the Olist marketplace "
        "(Brazil, 2016–2018).</div>",
        unsafe_allow_html=True,
    )

    t, dl, ex = M["totals"], M["delivery"], M["experience"]
    cols = st.columns(4)
    with cols[0]:
        kpi("Delivered GMV", f"R$ {t['gmv_delivered']/1e6:.2f}M", f"{t['delivered_orders']:,} delivered orders · AOV R$ {t['avg_order_value_delivered']:.0f}")
    with cols[1]:
        kpi("Late-delivery rate", f"{dl['late_rate_pct']:.2f}%", f"{dl['late_orders']:,} orders past the promised date", danger=True)
    with cols[2]:
        kpi("Avg review score", f"{t['avg_review_all_delivered']:.2f}", "On time 4.29 vs late 2.27", danger=False)
    with cols[3]:
        kpi("1-star reviews from late orders", f"{ex['late_share_of_all_one_star_reviews_pct']:.0f}%", f"{ex['one_star_reviews_from_late_orders']:,} of {ex['total_one_star_reviews']:,} 1-star reviews", danger=True)

    st.markdown("#### The monthly picture")
    m = D["monthly"]
    fig = go.Figure()
    fig.add_trace(go.Bar(
        x=m["month_dt"], y=m["delivered_orders"], name="Delivered orders",
        marker_color="rgba(95,183,178,0.55)", hovertemplate="%{x|%b %Y}<br>%{y:,} delivered orders<extra></extra>",
    ))
    fig.add_trace(go.Scatter(
        x=m["month_dt"], y=m["late_rate_pct"], name="Late-delivery rate (%)", yaxis="y2",
        mode="lines+markers", line=dict(color=CORAL, width=3), marker=dict(size=6, color=CORAL),
        hovertemplate="%{x|%b %Y}<br>%{y:.1f}% late<extra></extra>",
    ))
    fig.update_layout(
        **PLOT_LAYOUT, height=400, hovermode="x unified",
        xaxis=dict(dtick="M2", tickformat="%b %Y", showgrid=False),
        yaxis=dict(title="Delivered orders", gridcolor=GRID, zeroline=False),
        yaxis2=dict(title="Late rate (%)", overlaying="y", side="right", range=[0, 22], ticksuffix="%", showgrid=False),
    )
    st.plotly_chart(fig, width="stretch")

    c1, c2, c3 = st.columns(3)
    with c1:
        insight(f"<b>Late deliveries cluster in early 2018.</b> The rate hit <b>{M['monthly']['peak_late_rate_pct']:.1f}%</b> in March 2018, then fell to <b>{M['monthly']['best_late_rate_pct']:.1f}%</b> by June 2018 — proof the operation can recover.")
    with c2:
        insight(f"<b>Late delivery wrecks reviews.</b> Late orders average <b>{ex['avg_review_late']:.2f}</b> stars vs <b>{ex['avg_review_on_time']:.2f}</b> on time. They are only 6.8% of orders but produce <b>{ex['late_share_of_all_one_star_reviews_pct']:.0f}%</b> of all 1-star reviews.", danger=True)
    with c3:
        insight(f"<b>Handoff discipline matters.</b> Orders handed to the carrier after the seller's deadline arrive late <b>{M['handoff']['handoff_late_late_rate_pct']:.1f}%</b> of the time, vs <b>{M['handoff']['handoff_on_time_late_rate_pct']:.1f}%</b> when handed over on time.")

    st.markdown("#### How to use this dashboard")
    st.markdown(
        """
        - **Overview** — headline KPIs and the monthly trend.
        - **Delivery & SLA** — promised vs actual days, lateness buckets, and where late orders lose time.
        - **Experience Impact** — reviews and 180-day repeat purchase by delivery experience.
        - **Geography & Categories** — state and category scorecards with a ranked worst-first view.
        - **Seller Scorecard** — filter sellers by volume, find late-handoff offenders, and export a watchlist.
        - **Methodology** — joins, cleaning rules, definitions, limitations and how to reproduce.
        """
    )


# =====================================================================
# Page 2 — Delivery & SLA
# =====================================================================
elif page == "Delivery & SLA":
    st.markdown("## Delivery & SLA")
    st.markdown('<div class="hero-sub">Olist promises a delivery date at checkout. Every metric here asks one question: did the order arrive by the promised date — and if not, which stage lost the time?</div>', unsafe_allow_html=True)

    dl, hd = M["delivery"], M["handoff"]
    cols = st.columns(4)
    with cols[0]:
        kpi("Avg delivery time", f"{dl['avg_delivery_days']:.1f} days", f"Promised {dl['avg_promised_days']:.1f} days · {dl['on_time_rate_pct']:.1f}% on time")
    with cols[1]:
        kpi("Late orders", f"{dl['late_orders']:,}", f"{dl['late_rate_pct']:.2f}% of delivered orders", danger=True)
    with cols[2]:
        kpi("Avg days late (when late)", f"{dl['avg_days_late_when_late']:.1f} days", f"Late orders take {dl['late_avg_delivery_days']:.1f} days end-to-end vs {dl['on_time_avg_delivery_days']:.1f}", danger=True)
    with cols[3]:
        kpi("Late seller handoffs", f"{hd['orders_with_late_handoff']:,}", f"{dl['handoff_late_rate_pct']:.1f}% of orders handed over after deadline")

    st.markdown("#### Is late delivery a seller problem or a carrier problem?")
    c1, c2 = st.columns(2)
    with c1:
        fig = go.Figure()
        fig.add_trace(go.Bar(
            x=["Handoff on time", "Handoff after deadline"],
            y=[hd["handoff_on_time_late_rate_pct"], hd["handoff_late_late_rate_pct"]],
            marker_color=[TEAL, CORAL], width=[0.55, 0.55],
            text=[f"{hd['handoff_on_time_late_rate_pct']:.1f}% late", f"{hd['handoff_late_late_rate_pct']:.1f}% late"],
            textposition="outside", hovertemplate="%{x}<br>%{y:.1f}% arrive late<extra></extra>",
        ))
        fig.update_layout(**PLOT_LAYOUT, height=350, title="Late-delivery rate by seller handoff timeliness",
                          yaxis=dict(title="Arrive late (%)", gridcolor=GRID, zeroline=False, range=[0, 27], ticksuffix="%"),
                          xaxis=dict(showgrid=False))
        st.plotly_chart(fig, width="stretch")
    with c2:
        h = D["handoff"].copy()
        fig = go.Figure()
        fig.add_trace(go.Bar(x=["Seller handoff", "Carrier transit"], y=[2.60, 7.98], name="Delivered on time",
                             marker_color=TEAL, hovertemplate="%{x}<br>%{y:.1f} days (on time)<extra></extra>"))
        fig.add_trace(go.Bar(x=["Seller handoff", "Carrier transit"], y=[5.55, 27.89], name="Delivered late",
                             marker_color=CORAL, hovertemplate="%{x}<br>%{y:.1f} days (late)<extra></extra>"))
        fig.update_layout(**PLOT_LAYOUT, height=350, barmode="group", title="Where late orders lose time (avg days per stage)",
                          yaxis=dict(title="Average days", gridcolor=GRID, zeroline=False), xaxis=dict(showgrid=False))
        st.plotly_chart(fig, width="stretch")

    insight(f"<b>Both matter — but in different proportions.</b> Late orders spend <b>27.9 days in carrier transit vs 8.0</b> for on-time orders (the bigger absolute gap), and seller handoffs are <b>5.6 vs 2.6 days</b>. A late handoff is a strong early warning: it is associated with a <b>{hd['handoff_late_late_rate_pct']/hd['handoff_on_time_late_rate_pct']:.1f}×</b> higher late-delivery rate, and explains <b>{hd['late_orders_with_late_handoff_share_pct']:.0f}%</b> of late orders.")
    insight("<b>Careful with causality.</b> These are observational comparisons. Sellers with slow handoffs may also be in distant states or ship bulky goods. The seller scorecard is a prioritisation tool, not proof of blame.")

    st.markdown("#### Lateness buckets — the full distribution")
    b = D["bucket"].copy()
    display = b[[
        "lateness_bucket", "orders", "share_of_orders_pct", "avg_review", "one_star_share_pct",
        "avg_delivery_days", "avg_late_days", "avg_handoff_days", "avg_transit_days", "avg_order_value",
    ]].rename(columns={
        "lateness_bucket": "Lateness bucket", "orders": "Orders", "share_of_orders_pct": "Share of orders (%)",
        "avg_review": "Avg review", "one_star_share_pct": "1-star share (%)", "avg_delivery_days": "Avg delivery days",
        "avg_late_days": "Avg days late", "avg_handoff_days": "Avg handoff days", "avg_transit_days": "Avg transit days",
        "avg_order_value": "Avg order value (R$)",
    })
    st.dataframe(
        display.style.format({
            "Orders": "{:,.0f}", "Share of orders (%)": "{:.1f}", "Avg review": "{:.2f}",
            "1-star share (%)": "{:.1f}", "Avg delivery days": "{:.1f}", "Avg days late": "{:.1f}",
            "Avg handoff days": "{:.1f}", "Avg transit days": "{:.1f}", "Avg order value (R$)": "R$ {:,.0f}",
        }),
        width="stretch", hide_index=True,
    )
    st.caption("Late = delivered after the promised date (calendar-day comparison). ‘On time / early’ includes orders delivered up to 13.5 days before the promise on average — Olist builds a generous buffer into its estimate.")

    st.markdown("#### Monthly SLA view")
    m = D["monthly"]
    show_m = m[["month", "orders", "delivered_orders", "delivered_gmv", "avg_delivery_days", "avg_promised_days", "late_rate_pct", "handoff_late_rate_pct", "avg_review"]].copy()
    show_m.columns = ["Month", "Orders", "Delivered", "Delivered GMV (R$)", "Avg delivery days", "Avg promised days", "Late rate (%)", "Handoff late rate (%)", "Avg review"]
    show_m["Late rate (%)"] = show_m["Late rate (%)"].map(lambda v: f"{v:.1f}%")
    show_m["Handoff late rate (%)"] = show_m["Handoff late rate (%)"].map(lambda v: f"{v:.1f}%")
    st.dataframe(show_m.style.format({"Orders": "{:,.0f}", "Delivered": "{:,.0f}", "Delivered GMV (R$)": "R$ {:,.0f}", "Avg delivery days": "{:.1f}", "Avg promised days": "{:.1f}", "Avg review": "{:.2f}"}), width="stretch", hide_index=True, height=360)


# =====================================================================
# Page 3 — Experience Impact
# =====================================================================
elif page == "Experience Impact":
    st.markdown("## Experience Impact")
    st.markdown('<div class="hero-sub">Does a late delivery actually hurt the customer relationship? Two outcomes: the review left after delivery, and whether the customer comes back within 180 days.</div>', unsafe_allow_html=True)

    ex, rp = M["experience"], M["repeat"]
    cols = st.columns(4)
    with cols[0]:
        kpi("Avg review — on time", f"{ex['avg_review_on_time']:.2f}", f"{ex['five_star_share_on_time_pct']:.0f}% give 5 stars")
    with cols[1]:
        kpi("Avg review — late", f"{ex['avg_review_late']:.2f}", f"{ex['five_star_share_late_pct']:.1f}% give 5 stars", danger=True)
    with cols[2]:
        kpi("1-star share — late", f"{ex['one_star_share_late_pct']:.1f}%", f"vs {ex['one_star_share_on_time_pct']:.1f}% for on-time orders", danger=True)
    with cols[3]:
        kpi("Late share of all 1-star reviews", f"{ex['late_share_of_all_one_star_reviews_pct']:.0f}%", "6.8% of orders → 36.7% of 1-star reviews", danger=True)

    b = D["bucket"].set_index("lateness_bucket").reindex(BUCKETS).reset_index().rename(columns={"index": "lateness_bucket"})
    c1, c2 = st.columns(2)
    with c1:
        fig = go.Figure()
        fig.add_trace(go.Bar(
            x=b["lateness_bucket"], y=b["avg_review"], marker_color=BUCKET_COLORS,
            text=[f"{v:.2f}" for v in b["avg_review"]], textposition="outside",
            hovertemplate="%{x}<br>Avg review %{y:.2f}<extra></extra>",
        ))
        fig.update_layout(**PLOT_LAYOUT, height=360, title="Average review score by lateness",
                          yaxis=dict(gridcolor=GRID, zeroline=False, range=[0, 4.9]), xaxis=dict(showgrid=False))
        st.plotly_chart(fig, width="stretch")
    with c2:
        fig = go.Figure()
        fig.add_trace(go.Bar(
            x=b["lateness_bucket"], y=b["one_star_share_pct"], marker_color=BUCKET_COLORS,
            text=[f"{v:.0f}%" for v in b["one_star_share_pct"]], textposition="outside",
            hovertemplate="%{x}<br>%{y:.1f}% rate 1 star<extra></extra>",
        ))
        fig.update_layout(**PLOT_LAYOUT, height=360, title="Share of orders rated 1 star",
                          yaxis=dict(gridcolor=GRID, zeroline=False, range=[0, 82], ticksuffix="%"), xaxis=dict(showgrid=False))
        st.plotly_chart(fig, width="stretch")

    insight("Even <b>1–3 days late</b> cuts the average review from <b>4.29 to 3.29</b> and raises the 1-star share from <b>7% to 25%</b>. Beyond a week late, roughly <b>two in three</b> orders get 1 star. The relationship is steep, not gradual.")

    st.markdown("#### Does a late first delivery lose the customer? (180-day repeat purchase)")
    st.markdown(
        """<div class="method-card">
        <b>Design:</b> take each customer's <b>first delivered order</b>, split by whether it arrived on time or late, then check whether they placed another delivered order within <b>180 days</b>. Only first orders purchased on or before <b>31 Mar 2018</b> are included so every customer has a full 180-day observation window.
        </div>""",
        unsafe_allow_html=True,
    )
    rp_df = D["repeat"].rename(columns={
        "first_order_delivery": "First delivery", "customers": "Customers", "repeat_180": "Repeated within 180d",
        "repeat_rate_180d_pct": "Repeat rate (%)", "avg_review": "Avg first-order review",
        "one_star_share_pct": "1-star share (%)", "avg_first_order_value": "Avg first order (R$)",
    })
    st.dataframe(
        rp_df.style.format({
            "Customers": "{:,.0f}", "Repeated within 180d": "{:,.0f}", "Repeat rate (%)": "{:.2f}",
            "Avg first-order review": "{:.2f}", "1-star share (%)": "{:.1f}", "Avg first order (R$)": "R$ {:,.0f}",
        }),
        width="stretch", hide_index=True,
    )
    insight(
        f"<b>Honest result:</b> a late first delivery cuts 180-day repeat purchase from <b>{rp['repeat_rate_on_time_pct']:.2f}%</b> to <b>{rp['repeat_rate_late_pct']:.2f}%</b> "
        f"— a real but small <b>{rp['repeat_gap_pp']:.2f} pp</b> gap, because repeat purchase is rare on Olist overall ({rp['overall_repeat_rate_180d_pct']:.1f}%). "
        f"The review effect is far larger (<b>{rp['avg_review_on_time']:.2f} vs {rp['avg_review_late']:.2f}</b>). I would not overclaim that late delivery drives churn on this data — "
        "the stronger, better-evidenced impact is on reviews."
    )
    st.caption(f"Mature first orders analysed: {rp['mature_first_orders']:,}. Repeat = another delivered order within {rp['window_days']} days of the first purchase.")


# =====================================================================
# Page 4 — Geography & Categories
# =====================================================================
elif page == "Geography & Categories":
    st.markdown("## Geography & Categories")
    st.markdown('<div class="hero-sub">Where do late deliveries concentrate — by customer state and by product category?</div>', unsafe_allow_html=True)

    state = D["state"].copy()
    cat = D["category"].copy()

    tab1, tab2 = st.tabs(["🗺️ States", "📦 Categories"])

    with tab1:
        c1, c2, c3 = st.columns([1.2, 1, 1])
        with c1:
            min_orders = st.slider("Minimum delivered orders per state", 100, 5000, 300, step=50)
        with c2:
            sort_by = st.selectbox("Sort by", ["Late rate", "Delivered orders", "Delivered GMV", "Avg review"])
        with c3:
            top_n = st.slider("Show top", 5, 20, 12)

        s = state.loc[state["delivered_orders"] >= min_orders].copy()
        sort_map = {"Late rate": ("late_rate_pct", False), "Delivered orders": ("delivered_orders", False),
                    "Delivered GMV": ("delivered_gmv", False), "Avg review": ("avg_review", True)}
        col, asc = sort_map[sort_by]
        s = s.sort_values(col, ascending=asc).head(top_n).sort_values("late_rate_pct")

        fig = go.Figure(go.Bar(
            x=s["late_rate_pct"], y=s["state"], orientation="h",
            marker_color=s["late_rate_pct"], marker_colorscale="YlOrRd", marker_cmin=2, marker_cmax=22,
            text=[f"{v:.1f}%  ·  {n:,} orders" for v, n in zip(s["late_rate_pct"], s["delivered_orders"])],
            textposition="outside", hovertemplate="%{y}<br>%{x:.1f}% late<extra></extra>",
        ))
        fig.add_vline(x=M["delivery"]["late_rate_pct"], line_dash="dash", line_color=SLATE,
                      annotation_text=f"National avg {M['delivery']['late_rate_pct']:.1f}%", annotation_position="top right")
        fig.update_layout(**PLOT_LAYOUT, height=max(380, 34 * len(s)), title=f"Late-delivery rate by state (≥{min_orders:,} orders) · sorted by {sort_by.lower()}",
                          xaxis=dict(title="Delivered after promised date (%)", gridcolor=GRID, ticksuffix="%", range=[0, max(25, s["late_rate_pct"].max() * 1.25)]),
                          yaxis=dict(showgrid=False))
        st.plotly_chart(fig, width="stretch")

        big = state.loc[state["delivered_orders"] >= 300].sort_values("late_rate_pct", ascending=False)
        worst = big.iloc[0]
        rj = state.loc[state["state"] == "RJ"].iloc[0]
        sp = state.loc[state["state"] == "SP"].iloc[0]
        insight(
            f"<b>{worst['state']}</b> has the highest late rate among states with ≥300 orders (<b>{worst['late_rate_pct']:.1f}%</b>, {int(worst['delivered_orders']):,} orders). "
            f"But the biggest commercial exposure is <b>RJ</b>: <b>{rj['late_rate_pct']:.1f}%</b> late across <b>{int(rj['delivered_orders']):,}</b> orders "
            f"(R$ {rj['delivered_gmv']/1e6:.2f}M GMV). SP, the largest market, runs at <b>{sp['late_rate_pct']:.1f}%</b>."
        )
        st.markdown("#### State scorecard")
        st.dataframe(
            state.style.format({
                "delivered_orders": "{:,.0f}", "delivered_gmv": "R$ {:,.0f}", "avg_order_value": "R$ {:,.0f}",
                "avg_delivery_days": "{:.1f}", "avg_promised_days": "{:.1f}", "late_rate_pct": "{:.1f}%",
                "avg_review": "{:.2f}", "one_star_rate_pct": "{:.1f}%", "handoff_late_rate_pct": "{:.1f}%",
                "avg_handoff_days": "{:.1f}", "avg_transit_days": "{:.1f}",
            }),
            width="stretch", hide_index=True, height=420,
        )

    with tab2:
        c1, c2, c3 = st.columns([1.2, 1, 1])
        with c1:
            min_cat_orders = st.slider("Minimum delivered orders per category", 100, 3000, 500, step=100)
        with c2:
            cat_sort = st.selectbox("Rank categories by", ["Late rate (worst first)", "Lowest review", "Delivered orders", "Delivered GMV"])
        with c3:
            cat_top = st.slider("Show top", 5, 20, 10)

        cs = cat.loc[cat["delivered_orders"] >= min_cat_orders].copy()
        if cat_sort == "Late rate (worst first)":
            cs = cs.sort_values("late_rate_pct", ascending=False).head(cat_top)
        elif cat_sort == "Lowest review":
            cs = cs.sort_values("avg_review", ascending=True).head(cat_top)
        elif cat_sort == "Delivered orders":
            cs = cs.sort_values("delivered_orders", ascending=False).head(cat_top)
        else:
            cs = cs.sort_values("delivered_gmv", ascending=False).head(cat_top)
        cs_plot = cs.sort_values("late_rate_pct")

        fig = go.Figure(go.Bar(
            x=cs_plot["late_rate_pct"], y=cs_plot["category"], orientation="h",
            marker_color=cs_plot["late_rate_pct"], marker_colorscale="YlOrRd", marker_cmin=2, marker_cmax=14,
            text=[f"{v:.1f}%  ·  {n:,} orders" for v, n in zip(cs_plot["late_rate_pct"], cs_plot["delivered_orders"])],
            textposition="outside", hovertemplate="%{y}<br>%{x:.1f}% late<extra></extra>",
        ))
        fig.add_vline(x=M["delivery"]["late_rate_pct"], line_dash="dash", line_color=SLATE,
                      annotation_text=f"National avg {M['delivery']['late_rate_pct']:.1f}%", annotation_position="top right")
        fig.update_layout(**PLOT_LAYOUT, height=max(380, 36 * len(cs_plot)), title=f"Categories by late-delivery rate (≥{min_cat_orders:,} orders)",
                          xaxis=dict(title="Delivered after promised date (%)", gridcolor=GRID, ticksuffix="%", range=[0, max(15, cs_plot["late_rate_pct"].max() * 1.25)]),
                          yaxis=dict(showgrid=False))
        st.plotly_chart(fig, width="stretch")

        sc = cat.loc[cat["delivered_orders"] >= 300]
        worst_cat = sc.sort_values("late_rate_pct", ascending=False).iloc[0]
        low_rev = sc.sort_values("avg_review", ascending=True).iloc[0]
        insight(
            f"<b>{worst_cat['category'].replace('_', ' ')}</b> has the highest late rate among categories with ≥300 orders (<b>{worst_cat['late_rate_pct']:.1f}%</b>), "
            f"while <b>{low_rev['category'].replace('_', ' ')}</b> has the lowest average review (<b>{low_rev['avg_review']:.2f}</b> across {int(low_rev['delivered_orders']):,} orders). "
            "The scatter in the README shows the two move together — categories with later deliveries tend to have lower ratings."
        )
        st.markdown("#### Category scorecard")
        st.dataframe(
            cat.style.format({
                "delivered_orders": "{:,.0f}", "delivered_gmv": "R$ {:,.0f}", "avg_order_value": "R$ {:,.0f}",
                "avg_item_price": "R$ {:,.0f}", "avg_freight": "R$ {:,.0f}", "avg_delivery_days": "{:.1f}",
                "late_rate_pct": "{:.1f}%", "avg_review": "{:.2f}", "one_star_rate_pct": "{:.1f}%",
                "handoff_late_rate_pct": "{:.1f}%", "avg_handoff_days": "{:.1f}", "avg_transit_days": "{:.1f}",
            }),
            width="stretch", hide_index=True, height=420,
        )


# =====================================================================
# Page 5 — Seller Scorecard
# =====================================================================
elif page == "Seller Scorecard":
    st.markdown("## Seller Scorecard")
    st.markdown('<div class="hero-sub">622 sellers have at least 30 delivered orders. This page separates genuine operational problems from small-sample noise — and produces a watchlist an ops team can act on.</div>', unsafe_allow_html=True)

    seller = D["seller"].copy()
    c1, c2, c3 = st.columns([1.2, 1.2, 1])
    with c1:
        min_orders = st.slider("Minimum delivered orders", 10, 200, 30, step=5)
    with c2:
        min_late = st.slider("Minimum late rate (%)", 0, 30, 0, step=1)
    with c3:
        min_handoff = st.slider("Minimum late-handoff rate (%)", 0, 60, 0, step=5)

    s = seller.loc[
        (seller["orders"] >= min_orders)
        & (seller["late_rate_pct"] >= min_late)
        & (seller["handoff_late_rate_pct"].fillna(0) >= min_handoff)
    ].sort_values("late_rate_pct", ascending=False).copy()

    k1, k2, k3, k4 = st.columns(4)
    with k1:
        kpi("Sellers in view", f"{len(s):,}", f"of {len(seller):,} sellers with ≥1 delivered order")
    with k2:
        kpi("Orders in view", f"{int(s['orders'].sum()):,}", f"R$ {s['gmv'].sum()/1e6:.2f}M GMV")
    with k3:
        kpi("Orders late in view", f"{int(s['late_orders'].sum()):,}", f"{100*s['late_orders'].sum()/max(1,s['orders'].sum()):.1f}% weighted late rate", danger=True)
    with k4:
        kpi("Worst late rate in view", f"{s['late_rate_pct'].max() if len(s) else 0:.1f}%", "Highest in the current filter" if len(s) else "No sellers match", danger=True)

    st.markdown("#### Late handoffs vs late deliveries")
    plot_s = seller.loc[seller["orders"] >= min_orders].copy()
    fig = go.Figure(go.Scatter(
        x=plot_s["handoff_late_rate_pct"], y=plot_s["late_rate_pct"], mode="markers",
        marker=dict(
            size=np.sqrt(plot_s["orders"]) * 1.5, sizemode="diameter",
            color=plot_s["late_rate_pct"], colorscale="YlOrRd", cmin=0, cmax=30, opacity=0.8,
            colorbar=dict(title="Late rate %", thickness=14),
            line=dict(width=1, color="white"),
        ),
        customdata=plot_s[["seller_id", "seller_state", "orders", "late_rate_pct", "handoff_late_rate_pct", "avg_review", "gmv"]],
        hovertemplate="<b>%{customdata[0]}</b> (%{customdata[1]})<br>%{customdata[2]:,} orders · R$ %{customdata[6]:,.0f} GMV<br>Late rate: %{customdata[3]:.1f}%<br>Late handoff: %{customdata[4]:.1f}%<br>Avg review: %{customdata[5]:.2f}<extra></extra>",
    ))
    fig.add_hline(y=M["delivery"]["late_rate_pct"], line_dash="dash", line_color=SLATE,
                  annotation_text=f"Overall late rate {M['delivery']['late_rate_pct']:.1f}%", annotation_position="top left")
    fig.update_layout(**PLOT_LAYOUT, height=470, title="Each bubble is a seller · bubble size = delivered orders",
                      xaxis=dict(title="Share of seller's orders handed to carrier after deadline (%)", gridcolor=GRID, ticksuffix="%"),
                      yaxis=dict(title="Share of seller's orders delivered late (%)", gridcolor=GRID, ticksuffix="%"))
    st.plotly_chart(fig, width="stretch")

    insight(
        "<b>How to read it:</b> points in the upper right are the problem sellers — they miss handoff deadlines and their orders arrive late. "
        "Points high on the y-axis but low on the x-axis point to carrier or geography issues rather than seller behaviour. "
        "Bubble size matters: a 30% late rate on 40 orders is a watch-list item; a 10% late rate on 1,700 orders is an operational priority."
    )

    st.markdown("#### Seller watchlist")
    disp = s.copy()
    disp.insert(0, "Seller", disp["seller_id"].str[:10] + "…")
    disp = disp[["Seller", "seller_state", "orders", "gmv", "avg_order_value", "late_orders", "late_rate_pct",
                 "handoff_late_rate_pct", "avg_handoff_days", "avg_transit_days", "avg_review", "one_star_rate_pct", "seller_id"]].rename(columns={
        "seller_state": "State", "orders": "Orders", "gmv": "GMV (R$)", "avg_order_value": "AOV (R$)",
        "late_orders": "Late orders", "late_rate_pct": "Late rate (%)", "handoff_late_rate_pct": "Late handoff (%)",
        "avg_handoff_days": "Avg handoff days", "avg_transit_days": "Avg transit days",
        "avg_review": "Avg review", "one_star_rate_pct": "1-star share (%)",
    })
    st.dataframe(
        disp.drop(columns="seller_id").style.format({
            "Orders": "{:,.0f}", "GMV (R$)": "R$ {:,.0f}", "AOV (R$)": "R$ {:,.0f}", "Late orders": "{:,.0f}",
            "Late rate (%)": "{:.1f}%", "Late handoff (%)": "{:.1f}%", "Avg handoff days": "{:.1f}",
            "Avg transit days": "{:.1f}", "Avg review": "{:.2f}", "1-star share (%)": "{:.1f}%",
        }, na_rep="—"),
        width="stretch", hide_index=True, height=430,
    )
    st.download_button(
        "⬇️ Download filtered seller scorecard (CSV)",
        data=s.to_csv(index=False).encode("utf-8"),
        file_name="olist_seller_scorecard_filtered.csv",
        mime="text/csv",
    )
    st.caption("Late rate is computed on delivered orders with a delivery date. ‘Late handoff’ compares the carrier pickup timestamp with the seller's shipping deadline. Sellers with very few orders should be treated as noisy.")


# =====================================================================
# Page 6 — Methodology
# =====================================================================
else:
    st.markdown("## Methodology")
    st.markdown('<div class="hero-sub">Every join, rule and caveat an interviewer or reviewer needs to reproduce the numbers.</div>', unsafe_allow_html=True)

    q = M["data_quality"]
    st.markdown("#### 1 · Data sources and joins")
    st.markdown(
        """
        Eight Olist tables are joined at **order level**:
        - `orders` (99,441) — status and five timestamps.
        - `customers` — `customer_id` → `customer_unique_id`, state, city.
        - `order_items` — 112,650 lines → order count of items/sellers, price + freight, shipping deadline, dominant category (largest price share).
        - `order_payments` — summed to order value.
        - `order_reviews` — 99,224 rows → one per order (latest answer kept; **551 duplicate review rows removed**).
        - `products` + category translation + `sellers` — English category name and seller state.
        """
    )
    st.dataframe(
        pd.DataFrame({
            "Check": [
                "Raw orders", "Delivered orders (status)", "Delivered with delivery timestamp", "Delivered with both timestamps used for late analysis",
                "Cancelled or unavailable", "Orders with no item lines", "Orders with no payment row",
                "Reviews after dedupe", "Review coverage of orders", "Late orders (delivered after promise)", "Late-delivery rate", "Negative transit times (data quirk)",
            ],
            "Value": [
                f"{q['raw_rows']['orders']:,}", f"{q['delivered_orders']:,}", f"{q['delivered_orders'] - q['delivered_missing_delivery_date']:,}",
                f"{M['totals']['delivered_orders']:,}", f"{M['totals']['cancelled_or_unavailable']:,} ({M['totals']['cancel_or_unavailable_rate_pct']:.2f}%)",
                f"{q['orders_without_items']:,}", f"{q['orders_without_payment']:,}", f"{q['orders_with_review']:,}",
                f"{q['review_coverage_pct']:.1f}%", f"{M['delivery']['late_orders']:,}", f"{M['delivery']['late_rate_pct']:.2f}%", f"{q['negative_transit_days']}",
            ],
        }),
        hide_index=True, width="stretch",
    )
    st.caption("8 delivered orders have no delivery timestamp and are excluded from delivery-time metrics. The 23 negative transit times come from minute-level timestamp noise (delivered before carrier scan) and are kept only in averages — they do not affect the late flag materially.")

    st.markdown("#### 2 · Definitions")
    st.dataframe(
        pd.DataFrame({
            "Metric": ["Delivered", "Late / late rate", "Delivery days", "Promised days", "Handoff days", "Transit days", "Late handoff", "Avg review", "Repeat purchase (180d)", "GMV"],
            "Definition": [
                "order_status = 'delivered' AND delivery timestamp present AND promised date present (96,470 orders).",
                "Delivered calendar date > promised delivery date (both normalised to midnight). Late rate = late ÷ delivered.",
                "Delivered customer timestamp − purchase timestamp, in days.",
                "Promised delivery date − purchase date, in days.",
                "Carrier pickup timestamp − payment approval timestamp.",
                "Delivered customer timestamp − carrier pickup timestamp.",
                "Carrier pickup timestamp > the order's earliest seller shipping deadline (`shipping_limit_date`).",
                "Mean review_score (1–5) on delivered orders; 99.2% of orders have a review.",
                "First delivered order per customer_unique_id, purchased on/before 31 Mar 2018; repeated = another delivered order within 180 days.",
                "Payment value summed to order level (R$, not inflation-adjusted).",
            ],
        }),
        hide_index=True, width="stretch",
    )

    insight("<b>Why ‘calendar-day’ lateness?</b> Olist's promised date is a date (not a timestamp), usually stored at 00:00. Comparing the actual delivery calendar date with the promised date means an order delivered any time on the promised day counts as on time — the customer-friendly reading. Using the raw timestamp would make nearly every order on the promised day look late.")

    st.markdown("#### 3 · Why late delivery is described as a driver of reviews — and what is not claimed")
    st.markdown(
        """
        - Reviews are left **after** delivery and explicitly about the order, so the causal direction for *review score* is credible: a delivery arriving after the promised date is a failure the customer directly experiences.
        - For **repeat purchase** the evidence is weaker (2.75% vs 2.39%): late delivery is correlated with lower repeat rates, but customers who live far from sellers face both longer transit and different shopping habits. We report the gap, not a causal claim.
        - No experiment was run. If Olist wanted to size an intervention (e.g. earlier handoff cut-offs), the right design is a **holdout test** or a switchback by seller/region.
        """
    )

    st.markdown("#### 4 · Limitations")
    st.markdown(
        """
        - **Public, historical data (2016–2018).** Marketplace composition, logistics partners and promised-date algorithms have changed since. Treat findings as a template, not current benchmarks.
        - **Observational.** Late delivery is not randomly assigned. High-late-rate sellers may be small, distant or shipping bulky items.
        - **Small-sample noise in seller rankings.** Sellers with <30 orders are excluded from charts; the dashboard lets you raise or lower the threshold. A 30-order seller at 25% late can be a run of bad luck.
        - **No cost data.** We cannot value the margin lost on a late order or the cost of a faster handoff; GMV is not profit.
        - **Review coverage is not 100%.** 99.2% of orders have a review; missing reviews could be non-random.
        - **Repeat purchase is rare** on this marketplace (~2.7% within 180 days), so that analysis has low power.
        - **Severe 2018 months.** Sep–Oct 2018 are partial and excluded from the monthly trend; the full dataset is used for cross-sectional scorecards.
        """
    )

    st.markdown("#### 5 · Reproduce")
    st.code(
        "python src/etl.py          # raw Olist CSVs -> orders_enriched.parquet + items_enriched.parquet + data_quality.json\n"
        "python src/analysis.py     # DuckDB SQL, lateness buckets, repeat analysis, figures, metrics.json\n"
        "streamlit run dashboard/app.py\n"
        "pytest -q                  # invariant tests",
        language="bash",
    )
    st.caption("Source: Olist Brazilian E-Commerce Public Dataset (Kaggle: olistbr/brazilian-ecommerce), shared by Olist under CC BY-NC-SA 4.0. Currency: Brazilian reais (R$).")
