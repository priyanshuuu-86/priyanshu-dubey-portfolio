"""Interactive dashboard — Revenue-at-Risk & Customer Retention Control Tower.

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
CORAL = "#D95D39"
AMBER = "#E9A23B"
SLATE = "#64748B"
GRID = "#E2E8F0"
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

st.set_page_config(
    page_title="Retention Control Tower | Priyanshu Dubey",
    page_icon="📊",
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
    .hero-sub { font-size: 1.0rem; color: #64748B; max-width: 900px; margin-bottom: 1.25rem; line-height: 1.55; }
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
    div[data-testid="stMetric"] { background: #fff; border: 1px solid #E2E8F0; border-radius: 14px; padding: 12px 14px; }
    .small-muted { color: #64748B; font-size: .84rem; }
    .stTabs [data-baseweb="tab-list"] { gap: 8px; }
    .stTabs [data-baseweb="tab"] { background: #FFFFFF; border: 1px solid #E2E8F0; border-radius: 10px; padding: 8px 14px; }
    @media (max-width: 900px) { .kpi-grid { grid-template-columns: repeat(2, minmax(0, 1fr)); } }
</style>
""",
    unsafe_allow_html=True,
)


# =====================================================================
# Data loading
# =====================================================================
@st.cache_data
def load_data():
    with open(METRICS_PATH) as f:
        metrics = json.load(f)
    monthly = pd.read_csv(TABLES / "monthly_kpis.csv")
    monthly["month_dt"] = pd.to_datetime(monthly["month"] + "-01")
    data = {
        "metrics": metrics,
        "monthly": monthly,
        "rfm": pd.read_csv(TABLES / "rfm_summary.csv"),
        "risk": pd.read_csv(TABLES / "risk_summary.csv"),
        "at_risk": pd.read_csv(TABLES / "at_risk_accounts.csv"),
        "features": pd.read_csv(TABLES / "customer_features.csv"),
        "cohort": pd.read_csv(TABLES / "cohort_retention.csv", index_col=0),
        "avg_curve": pd.read_csv(TABLES / "cohort_average_curve.csv"),
        "pareto": pd.read_csv(TABLES / "customer_pareto.csv"),
        "backtest": pd.read_csv(TABLES / "backtest_summary.csv"),
        "risk_country": pd.read_csv(TABLES / "risk_by_country.csv"),
        "country": pd.read_csv(TABLES / "country_summary.csv"),
    }
    return data


D = load_data()
M = D["metrics"]

PLOT_LAYOUT = dict(
    paper_bgcolor="rgba(0,0,0,0)",
    plot_bgcolor="rgba(0,0,0,0)",
    font=dict(family="system-ui, -apple-system, Segoe UI, sans-serif", color=SLATE, size=12),
    margin=dict(l=10, r=10, t=30, b=10),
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
    st.markdown("## 📊 Retention Control Tower")
    st.caption("Project 01 · Data Analyst portfolio")
    st.markdown(
        '<span class="pill pill-teal">Python + SQL</span>'
        '<span class="pill pill-amber">DuckDB</span>'
        '<span class="pill pill-coral">Streamlit</span>',
        unsafe_allow_html=True,
    )
    st.markdown("---")
    page = st.radio(
        "Navigate",
        ["Overview", "Retention & Risk", "Segments & Cohorts", "Account Explorer", "Methodology"],
        label_visibility="collapsed",
    )
    st.markdown("---")
    st.markdown(
        f"**Snapshot date**  \n{M['snapshot_date']}  \n\n"
        f"**Dataset**  \nUCI Online Retail II  \n\n"
        f"**Rows analysed**  \n{M['data_quality']['customer_sales_rows']:,} identified-customer lines  \n\n"
        f"**Customers**  \n{M['data_quality']['unique_customers']:,}  \n\n"
        f"**Active base (12m)**  \n{M['customer_base']['active_customers_12m']:,}"
    )
    st.caption("Built by Priyanshu Dubey · Data Analyst / Data Scientist")


# =====================================================================
# Page 1 — Overview
# =====================================================================
if page == "Overview":
    st.markdown('<div class="hero-title">Revenue-at-Risk & Retention Control Tower</div>', unsafe_allow_html=True)
    st.markdown(
        '<div class="hero-sub">Who is about to leave, how much revenue is exposed, and where a retention team should act first. '
        "Built from 1M+ retail transactions with a transparent, backtested risk score.</div>",
        unsafe_allow_html=True,
    )

    cols = st.columns(4)
    with cols[0]:
        kpi("Identified revenue", f"£{M['customer_base']['identified_revenue_gbp']/1e6:.2f}M", "5,878 customers · Dec 2009–Dec 2011")
    with cols[1]:
        kpi("Active customers (12m)", f"{M['customer_base']['active_customers_12m']:,}", f"£{M['customer_base']['active_revenue_12m_gbp']/1e6:.2f}M trailing-12m revenue")
    with cols[2]:
        kpi("Repeat customer rate", f"{M['customer_base']['repeat_customer_rate_pct']:.1f}%", f"AOV £{M['customer_base']['aov_gbp']:,.0f} across {M['customer_base']['customer_orders']:,} orders")
    with cols[3]:
        kpi("Revenue at risk", f"£{M['risk']['revenue_at_risk_gbp']/1e6:.2f}M", f"{M['risk']['revenue_at_risk_share_pct']:.1f}% of active 12m revenue", danger=True)

    st.markdown("#### Business trend")
    metric_choice = st.radio(
        "Choose a trend metric",
        ["Revenue", "Orders", "Active customers", "AOV"],
        horizontal=True,
        label_visibility="collapsed",
    )
    col_map = {"Revenue": ("revenue", "£"), "Orders": ("orders", ""), "Active customers": ("active_customers", ""), "AOV": ("aov", "£")}
    col_name, prefix = col_map[metric_choice]
    fig = go.Figure()
    fig.add_trace(
        go.Scatter(
            x=D["monthly"]["month_dt"], y=D["monthly"][col_name], mode="lines+markers",
            line=dict(color=TEAL, width=3), marker=dict(size=6, color=TEAL),
            fill="tozeroy", fillcolor="rgba(14,124,134,0.08)",
            hovertemplate=f"%{{x|%b %Y}}<br>{metric_choice}: {prefix}%{{y:,.0f}}<extra></extra>",
            name=metric_choice,
        )
    )
    fig.update_layout(**PLOT_LAYOUT, height=360, yaxis=dict(gridcolor=GRID, zeroline=False, tickprefix=prefix), xaxis=dict(gridcolor="rgba(0,0,0,0)", dtick="M3", tickformat="%b %Y"))
    st.plotly_chart(fig, width="stretch")

    c1, c2, c3 = st.columns(3)
    with c1:
        insight(f"<b>Q4 is the seasonal peak.</b> November revenue reached <b>£{M['trend']['peak_revenue_gbp']/1e6:.2f}M</b> in 2010 and £{M['trend']['latest_revenue_gbp']/1e6:.2f}M in 2011 — then fell sharply in January.")
    with c2:
        insight(f"<b>Revenue is concentrated.</b> The top <b>20%</b> of customers generate <b>{M['concentration']['top_20pct_revenue_share_pct']:.1f}%</b> of lifetime revenue. Retention should be prioritised, not sprayed evenly.")
    with c3:
        insight(f"<b>1 in 3 active customers is high risk.</b> That is <b>{M['risk']['at_risk_customers']:,}</b> customers carrying <b>£{M['risk']['revenue_at_risk_gbp']/1e6:.2f}M</b> of trailing-12m revenue.", danger=True)

    st.markdown("#### How to read this dashboard")
    st.markdown(
        """
        - **Overview** — headline KPIs and the 24-month revenue trend.
        - **Retention & Risk** — the transparent risk score, backtest results, and the priority account list.
        - **Segments & Cohorts** — RFM segments, Pareto concentration, and monthly cohort retention.
        - **Account Explorer** — filter, inspect, and export the account-level action list.
        - **Methodology** — cleaning funnel, definitions, formulas, limitations, and reproducibility.
        """
    )


# =====================================================================
# Page 2 — Retention & Risk
# =====================================================================
elif page == "Retention & Risk":
    st.markdown("## Retention & Risk")
    st.markdown('<div class="hero-sub">A simple, explainable score built from two leading indicators: how long since the last order, and how sharply 90-day revenue has fallen.</div>', unsafe_allow_html=True)

    cols = st.columns(4)
    with cols[0]:
        kpi("High-risk accounts", f"{M['risk']['at_risk_customers']:,}", f"{M['risk']['at_risk_customer_share_pct']:.1f}% of active customers", danger=True)
    with cols[1]:
        kpi("Revenue at risk", f"£{M['risk']['revenue_at_risk_gbp']/1e6:.2f}M", "Trailing-12m value of High-risk accounts", danger=True)
    with cols[2]:
        kpi("Share of active revenue", f"{M['risk']['revenue_at_risk_share_pct']:.1f}%", "Active-base revenue exposed", danger=True)
    with cols[3]:
        kpi("Retention gap (backtest)", f"{M['backtest']['retention_gap_pp']:.1f} pp", "High vs Low risk, next 90 days")

    c1, c2 = st.columns(2)
    risk_order = ["High", "Medium", "Low"]
    r = D["risk"].set_index("risk_tier").reindex(risk_order)
    with c1:
        fig = go.Figure(go.Bar(
            x=risk_order, y=r["customers"], marker_color=[RISK_COLORS[x] for x in risk_order],
            text=[f"{int(v):,}" for v in r["customers"]], textposition="outside",
            hovertemplate="%{x} risk<br>%{y:,} customers<extra></extra>",
        ))
        fig.update_layout(**PLOT_LAYOUT, height=330, title="Customers by risk tier", yaxis=dict(gridcolor=GRID, zeroline=False), xaxis=dict(showgrid=False))
        st.plotly_chart(fig, width="stretch")
    with c2:
        fig = go.Figure(go.Bar(
            x=risk_order, y=r["revenue_12m"] / 1e6, marker_color=[RISK_COLORS[x] for x in risk_order],
            text=[f"£{v:.2f}M" for v in r["revenue_12m"] / 1e6], textposition="outside",
            hovertemplate="%{x} risk<br>£%{y:.2f}M trailing-12m revenue<extra></extra>",
        ))
        fig.update_layout(**PLOT_LAYOUT, height=330, title="Trailing-12m revenue by risk tier (£M)", yaxis=dict(gridcolor=GRID, zeroline=False), xaxis=dict(showgrid=False))
        st.plotly_chart(fig, width="stretch")

    st.markdown("#### Backtest: does the risk score actually predict behaviour?")
    b = D["backtest"].set_index("risk_tier").reindex(risk_order)
    fig = go.Figure()
    fig.add_trace(go.Bar(
        x=risk_order, y=b["retention_rate_pct"], name="Bought again in next 90 days (%)",
        marker_color=[RISK_COLORS[x] for x in risk_order],
        text=[f"{v:.1f}%" for v in b["retention_rate_pct"]], textposition="outside",
        hovertemplate="%{x} risk<br>%{y:.1f}% retained<extra></extra>",
    ))
    fig.update_layout(
        **PLOT_LAYOUT, height=340, title="Backtest retention rate — scores built 10 Sep 2011, outcomes over next 90 days",
        yaxis=dict(gridcolor=GRID, zeroline=False, range=[0, 105], ticksuffix="%"), xaxis=dict(showgrid=False),
    )
    st.plotly_chart(fig, width="stretch")
    insight(
        f"<b>Backtest result:</b> High-risk accounts bought again at <b>{M['backtest']['high_risk_retention_90d_pct']:.1f}%</b> over the next 90 days, "
        f"versus <b>{M['backtest']['low_risk_retention_90d_pct']:.1f}%</b> for Low risk — a <b>{M['backtest']['retention_gap_pp']:.1f} percentage-point gap</b>. "
        f"Average 90-day follow-on revenue was <b>£{M['backtest']['avg_forward_90d_revenue_by_tier_gbp']['High']:,.0f}</b> vs <b>£{M['backtest']['avg_forward_90d_revenue_by_tier_gbp']['Low']:,.0f}</b>."
    )

    st.markdown("#### Priority accounts — start here")
    top_n = st.slider("Number of High-risk accounts to show", 10, 50, 20, step=5)
    at_risk = D["at_risk"].sort_values("monetary_12m", ascending=False).head(top_n).copy()
    at_risk.insert(0, "Account", at_risk["customer_id"].map(lambda x: f"CUST-{int(x)}"))
    show = at_risk[[
        "Account", "country", "rfm_segment", "risk_score", "recency_days",
        "freq_12m", "monetary_12m", "revenue_change_90d_pct",
    ]].rename(columns={
        "country": "Country", "rfm_segment": "RFM segment", "risk_score": "Risk score",
        "recency_days": "Days since last order", "freq_12m": "Orders (12m)",
        "monetary_12m": "Revenue (12m, £)", "revenue_change_90d_pct": "90-day revenue change (%)",
    })
    st.dataframe(
        show.style.format({
            "Risk score": "{:.0f}", "Days since last order": "{:.0f}", "Orders (12m)": "{:.0f}",
            "Revenue (12m, £)": "£{:,.0f}", "90-day revenue change (%)": "{:+.0f}%",
        }),
        width="stretch", hide_index=True, height=390,
    )
    st.caption("High risk = risk score ≥ 35. Revenue at risk = trailing-12-month monetary value of a High-risk account. Table shows the highest-value accounts first.")

    st.markdown("#### Recommended 90-day plays")
    c1, c2, c3 = st.columns(3)
    with c1:
        insight("<b>1 · Protect the top of the list.</b> Assign the highest-value High-risk accounts to named account managers within 7 days. Lead with a relevance-based check-in, not a blanket discount.")
    with c2:
        insight("<b>2 · Build a 30/60/90 win-back journey.</b> High-risk accounts with no order in 90+ days need a structured nudge sequence; measure reactivation and incremental revenue, not opens.")
    with c3:
        insight("<b>3 · Fix the Q1 reset.</b> Revenue falls sharply after November. Pre-book January demand in December with seasonal bundles and replenishment reminders.")


# =====================================================================
# Page 3 — Segments & Cohorts
# =====================================================================
elif page == "Segments & Cohorts":
    st.markdown("## Segments & Cohorts")
    st.markdown('<div class="hero-sub">Where value sits today, which segments deserve protection, and how retention behaves after the first purchase.</div>', unsafe_allow_html=True)

    c1, c2 = st.columns([1.15, 1])
    with c1:
        rfm = D["rfm"].sort_values("revenue_12m", ascending=True)
        fig = go.Figure()
        fig.add_trace(go.Bar(
            y=rfm["rfm_segment"], x=rfm["customer_share_pct"], name="Share of customers (%)", orientation="h",
            marker_color="#CBD5E1", hovertemplate="%{y}<br>%{x:.1f}% of customers<extra></extra>",
        ))
        fig.add_trace(go.Bar(
            y=rfm["rfm_segment"], x=rfm["revenue_share_pct"], name="Share of revenue (%)", orientation="h",
            marker_color=[SEGMENT_COLORS.get(s, SLATE) for s in rfm["rfm_segment"]],
            hovertemplate="%{y}<br>%{x:.1f}% of revenue<extra></extra>",
        ))
        fig.update_layout(**PLOT_LAYOUT, barmode="group", height=430, title="RFM segments: customers vs revenue share",
                          xaxis=dict(gridcolor=GRID, zeroline=False, ticksuffix="%"), yaxis=dict(showgrid=False))
        st.plotly_chart(fig, width="stretch")
    with c2:
        p = D["pareto"].sort_values("revenue_rank")
        p["customer_pct"] = 100 * p["revenue_rank"] / len(p)
        fig = go.Figure()
        fig.add_trace(go.Scatter(
            x=p["customer_pct"], y=p["cumulative_revenue_share_pct"], mode="lines",
            line=dict(color=NAVY, width=3), fill="tozeroy", fillcolor="rgba(95,183,178,0.12)",
            hovertemplate="Top %{x:.1f}% of customers<br>%{y:.1f}% of revenue<extra></extra>", name="Cumulative revenue",
        ))
        for mark in [10, 20, 30]:
            idx = max(1, int(round(len(p) * mark / 100))) - 1
            share = float(p.iloc[idx]["cumulative_revenue_share_pct"])
            fig.add_trace(go.Scatter(
                x=[mark], y=[share], mode="markers+text", text=[f"{mark}% → {share:.0f}%"], textposition="middle right",
                textfont=dict(color=CORAL, size=12), marker=dict(color=CORAL, size=9), showlegend=False, hoverinfo="skip",
            ))
        fig.add_hline(y=80, line_dash="dash", line_color=SLATE, annotation_text="80% of revenue", annotation_position="top left")
        fig.update_layout(**PLOT_LAYOUT, height=430, title="Pareto curve: revenue concentration",
                          xaxis=dict(gridcolor="rgba(0,0,0,0)", range=[0, 100], ticksuffix="%"),
                          yaxis=dict(gridcolor=GRID, zeroline=False, range=[0, 105], ticksuffix="%"))
        st.plotly_chart(fig, width="stretch")

    insight(
        f"<b>Champions are {M['rfm']['top_segment_customer_share_pct']:.1f}% of active customers but drive {M['rfm']['top_segment_revenue_share_pct']:.1f}% of revenue.</b> "
        f"The top 20% of all identified customers generate {M['concentration']['top_20pct_revenue_share_pct']:.1f}% of lifetime revenue — protect the base before chasing new logos."
    )

    st.markdown("#### Cohort retention — where the leak happens")
    cohort = D["cohort"].copy()
    cols_show = [c for c in cohort.columns if int(c.split("_")[1]) <= 12]
    cohort = cohort[cols_show]
    z = cohort.values.astype(float)
    text = np.where(np.isnan(z), "", np.round(z, 0)).astype(str)
    text = np.where(text == "nan", "", text)
    z_plot = np.where(np.isnan(z), None, z)
    fig = go.Figure(go.Heatmap(
        z=z_plot, x=[int(c.split("_")[1]) for c in cols_show], y=cohort.index.astype(str),
        colorscale="YlGnBu", zmin=0, zmax=55, text=text, texttemplate="%{text}",
        hovertemplate="Cohort %{y}<br>Month %{x}<br>%{z:.0f}% retained<extra></extra>",
        colorbar=dict(title="Retention (%)", thickness=14),
    ))
    fig.update_layout(**PLOT_LAYOUT, height=650, title="Cohort retention by month since first purchase",
                      xaxis=dict(title="Months since first purchase", dtick=1, showgrid=False),
                      yaxis=dict(title="First-purchase cohort", autorange="reversed"))
    st.plotly_chart(fig, width="stretch")

    c1, c2 = st.columns([1.2, 1])
    with c1:
        ac = D["avg_curve"]
        fig = go.Figure()
        fig.add_trace(go.Scatter(
            x=ac["month_since_first_purchase"], y=ac["avg_retention_pct"], mode="lines+markers",
            line=dict(color=TEAL, width=3), marker=dict(size=6, color=TEAL),
            hovertemplate="Month %{x}<br>Avg retention %{y:.1f}%<extra></extra>", name="Avg retention",
        ))
        fig.update_layout(**PLOT_LAYOUT, height=290, title="Average retention curve",
                          xaxis=dict(title="Months since first purchase", dtick=2, showgrid=False),
                          yaxis=dict(gridcolor=GRID, zeroline=False, ticksuffix="%"))
        st.plotly_chart(fig, width="stretch")
    with c2:
        insight(
            f"<b>Month 1 averages {M['cohort']['month_1_avg_retention_pct']:.1f}%.</b> Among cohorts observed at month 12, retention is still around "
            f"<b>{M['cohort']['month_12_avg_retention_pct']:.1f}%</b>. The biggest drop happens between the first and second purchase — that is where onboarding and second-order offers matter most."
        )
        insight("<b>Read with care:</b> later cohorts have shorter observation windows. The heatmap only shows month 0–12 and leaves unobserved months blank.")
        insight("<b>Statistical note:</b> cohort denominators are fixed at each cohort's size; month 0 is 100% by definition. Later-month rates use only customers whose window is observed.")


# =====================================================================
# Page 4 — Account Explorer
# =====================================================================
elif page == "Account Explorer":
    st.markdown("## Account Explorer")
    st.markdown('<div class="hero-sub">Filter the active base, inspect the accounts that need action, and export a clean list for a CRM or retention workflow.</div>', unsafe_allow_html=True)

    f = D["features"].copy()
    tier_order = ["High", "Medium", "Low"]
    f["risk_tier"] = pd.Categorical(f["risk_tier"], categories=tier_order, ordered=True)

    c1, c2, c3, c4 = st.columns([1.1, 1.25, 1.2, 1.0])
    with c1:
        tiers = st.multiselect("Risk tier", tier_order, default=["High"])
    with c2:
        segments = st.multiselect("RFM segment", sorted(f["rfm_segment"].dropna().unique().tolist()), default=[])
    with c3:
        countries = st.multiselect("Country", sorted(f["country"].dropna().unique().tolist()), default=[])
    with c4:
        min_value = st.number_input("Min 12m revenue (£)", min_value=0, value=0, step=100)

    view = f.loc[f["risk_tier"].isin(tiers) if tiers else True].copy()
    if segments:
        view = view.loc[view["rfm_segment"].isin(segments)]
    if countries:
        view = view.loc[view["country"].isin(countries)]
    view = view.loc[view["monetary_12m"] >= min_value]
    view = view.sort_values("monetary_12m", ascending=False)

    k1, k2, k3, k4 = st.columns(4)
    with k1:
        kpi("Accounts in view", f"{len(view):,}", "Matches current filters")
    with k2:
        kpi("12m revenue in view", f"£{view['monetary_12m'].sum()/1e6:.2f}M", f"{100*view['monetary_12m'].sum()/f['monetary_12m'].sum():.1f}% of active revenue")
    with k3:
        kpi("High-risk revenue in view", f"£{view['revenue_at_risk'].sum()/1e6:.2f}M", "Trailing-12m value of High-risk rows", danger=True)
    with k4:
        kpi("Avg 12m value", f"£{view['monetary_12m'].mean() if len(view) else 0:,.0f}", f"Median £{view['monetary_12m'].median() if len(view) else 0:,.0f}")

    st.markdown("#### Account list")
    display = view.copy()
    display.insert(0, "Account", display["customer_id"].map(lambda x: f"CUST-{int(x)}"))
    display = display[[
        "Account", "country", "rfm_segment", "risk_tier", "risk_score", "recency_days",
        "freq_12m", "monetary_12m", "aov_12m", "revenue_change_90d_pct", "value_tier",
    ]].rename(columns={
        "country": "Country", "rfm_segment": "RFM segment", "risk_tier": "Risk tier",
        "risk_score": "Risk score", "recency_days": "Days since last order",
        "freq_12m": "Orders (12m)", "monetary_12m": "Revenue (12m, £)",
        "aov_12m": "AOV (12m, £)", "revenue_change_90d_pct": "90d revenue change (%)", "value_tier": "Value tier",
    })
    st.dataframe(
        display.style.format({
            "Risk score": "{:.0f}", "Days since last order": "{:.0f}", "Orders (12m)": "{:.0f}",
            "Revenue (12m, £)": "£{:,.0f}", "AOV (12m, £)": "£{:,.0f}", "90d revenue change (%)": "{:+.0f}%",
        }, na_rep="—"),
        width="stretch", hide_index=True, height=560,
    )
    st.download_button(
        "⬇️ Download filtered accounts (CSV)",
        data=view.to_csv(index=False).encode("utf-8"),
        file_name="retention_filtered_accounts.csv",
        mime="text/csv",
    )
    st.caption("Account IDs are public dataset customer IDs, shown as CUST-xxxxx for readability. Missing 90-day change means no spend in the prior 90-day window — interpret cautiously.")


# =====================================================================
# Page 5 — Methodology
# =====================================================================
else:
    st.markdown("## Methodology")
    st.markdown('<div class="hero-sub">Definitions, data-quality steps, formulas, and limitations — everything an interviewer or reviewer needs to reproduce the work.</div>', unsafe_allow_html=True)

    q = M["data_quality"]
    st.markdown("#### 1 · Data cleaning funnel")
    st.dataframe(
        pd.DataFrame({
            "Stage": [
                "Raw rows (two annual sheets)", "Exact duplicate business rows removed",
                "Cancelled / adjustment invoices removed", "Non-positive quantity removed",
                "Non-positive price removed", "Valid sales rows", "Rows without Customer ID (excluded from customer analysis)",
                "Customer-identified rows analysed",
            ],
            "Rows": [
                f"{q['raw_rows']:,}", f"{q['duplicates_removed']:,}", f"{q['cancelled_invoice_rows_removed']:,}",
                f"{q['nonpositive_quantity_rows_removed']:,}", f"{q['nonpositive_price_rows_removed']:,}",
                f"{q['valid_sales_rows']:,}", f"{q['missing_customer_rows']:,}", f"{q['customer_sales_rows']:,}",
            ],
        }),
        hide_index=True, width="stretch",
    )
    st.caption(
        f"Valid sales revenue = £{q['valid_sales_revenue_gbp']/1e6:.2f}M. Customer-identified revenue = £{q['customer_sales_revenue_gbp']/1e6:.2f}M "
        f"({100 - q['missing_customer_revenue_share_pct']:.1f}% of valid revenue). Guest/unidentified revenue is excluded from RFM and risk scoring."
    )

    st.markdown("#### 2 · Feature definitions")
    st.dataframe(
        pd.DataFrame({
            "Feature": ["Recency (days)", "Frequency (12m)", "Monetary (12m)", "Prior 90-day revenue", "Last 90-day revenue", "90-day revenue change", "Active base"],
            "Definition": [
                "Snapshot date (10 Dec 2011) minus last purchase date; snapshot is the day after the final transaction on 9 Dec 2011.",
                "Distinct invoices in the trailing 365 days: (9 Dec 2010, 9 Dec 2011].",
                "Sum of revenue in the trailing 365 days.",
                "Revenue in (12 Jun 2011, 10 Sep 2011] for the final snapshot.",
                "Revenue in (10 Sep 2011, 9 Dec 2011] for the final snapshot.",
                "(Last 90d ÷ Prior 90d − 1) × 100; undefined when prior 90d = 0.",
                "Customers with at least one order in the trailing 365 days (4,264 customers; £8.58M).",
            ],
        }),
        hide_index=True, width="stretch",
    )

    st.markdown("#### 3 · RFM scoring")
    st.markdown(
        """
        - Each active customer gets an R, F, and M score from **1 to 5** using rank-based quintiles.
        - **R:** recent = 5, least recent = 1. **F:** most orders = 5. **M:** highest 12-month revenue = 5.
        - Segments use explicit rules (e.g., Champions = R≥4, F≥4, M≥4; Can't Lose Them = R≤2, M≥4).
        - Scores are relative to the active base, not absolute. A “5” means top quintile of this dataset.
        """
    )

    st.markdown("#### 4 · Retention risk score (0–85)")
    st.markdown(
        """
        <div class="method-card">
        <b>Recency points (max 50):</b> &gt;180 days = 50 · 121–180 = 35 · 91–120 = 25 · 61–90 = 15 · 31–60 = 5 · ≤30 = 0<br>
        <b>90-day decline points (max 35):</b> drop ≥50% = 35 · drop 25–50% = 20 · any drop &gt;0% = 10 · no prior-90d spend = 0<br>
        <b>Tier:</b> High ≥35 · Medium 15–34 · Low &lt;15<br>
        <b>Revenue at risk</b> = trailing-12-month revenue of High-risk accounts (not a forecast of lost revenue; it is the value exposed if no action is taken).
        </div>
        """,
        unsafe_allow_html=True,
    )
    insight("<b>Why value is not in the risk score:</b> a healthy, high-value customer should stay Low risk. Value is used separately to rank the High-risk list and calculate revenue at risk. This keeps risk and priority conceptually clean — and avoids labelling every top customer as ‘at risk’.")
    insight("<b>Backtest design:</b> rebuild the score using only data up to 10 Sep 2011, then observe whether each customer bought again between 11 Sep and 9 Dec 2011. Result: High risk = 39.8% retained vs Low risk = 69.2% (29.4 pp gap). This validates the score against future behaviour.")

    st.markdown("#### 5 · Limitations")
    st.markdown(
        """
        - **Observational, not causal.** The dashboard flags risk; it does not prove that a discount or call will save the account. Test interventions with a holdout group.
        - **Public, older dataset.** UCI Online Retail II is a UK-based giftware wholesaler, Dec 2009–Dec 2011. Patterns are illustrative, not current market benchmarks.
        - **Rule-based score, not ML.** The score is transparent by design. A churn model could improve ranking, but would need proper validation and monitoring.
        - **90-day change can mislead** for seasonal buyers or customers with zero prior-90-day spend; those rows are shown as “—”.
        - **Customer-identified revenue only.** 15.1% of valid revenue has no Customer ID and is excluded from customer-level metrics.
        - **Dec 2011 is partial.** Trend and cohort analysis stop at Nov 2011; the risk snapshot uses all data through 9 Dec 2011.
        - **Monetary includes all valid sales lines** (including postage/manual fees); non-product lines are only 1.8% of customer revenue, so the effect is small but noted.
        """
    )

    st.markdown("#### 6 · Reproduce")
    st.code(
        "python src/etl.py        # raw Excel -> clean parquet + data_quality.json\n"
        "python src/analysis.py   # SQL, RFM, risk score, cohorts, backtest, charts\n"
        "streamlit run dashboard/app.py",
        language="bash",
    )
    st.caption("Source: Chen, D. (2012). Online Retail II [Dataset]. UCI Machine Learning Repository. DOI: 10.24432/C5CG6D.")
