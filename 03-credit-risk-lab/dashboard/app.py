"""Interactive dashboard — Credit Default Risk: Explainable Scorecard & Decision Simulator.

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
from sklearn.calibration import calibration_curve
from sklearn.metrics import average_precision_score, precision_recall_curve, roc_curve

ROOT = Path(__file__).resolve().parents[1]
TABLES = ROOT / "outputs" / "tables"
OUTPUTS = ROOT / "outputs"

NAVY = "#12263A"
TEAL = "#0E7C86"
AQUA = "#5FB7B2"
CORAL = "#D95D39"
AMBER = "#E9A23B"
SLATE = "#64748B"
GRID = "#E2E8F0"
BAND_COLORS = ["#0E7C86", "#3E9E9A", "#E9A23B", "#E9834A", "#D95D39"]

st.set_page_config(
    page_title="Credit Risk Lab | Priyanshu Dubey",
    page_icon="🏦",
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
    .small-muted { color: #64748B; font-size: .84rem; }
    @media (max-width: 900px) { .kpi-grid { grid-template-columns: repeat(2, minmax(0, 1fr)); } }
</style>
""",
    unsafe_allow_html=True,
)

FEATURE_LABELS = {
    "EXT_SOURCE_MEAN": "External credit score (mean of 3)",
    "CREDIT_TERM_MONTHS": "Loan term (months)",
    "CODE_GENDER": "Gender",
    "ORGANIZATION_TYPE": "Employer / organisation type",
    "BUREAU_DEBT_TO_CREDIT": "Bureau debt ÷ credit",
    "PREV_CNT_PAYMENT_MEAN": "Prev. loan term (months)",
    "OWN_CAR_AGE": "Car age (years)",
    "PREV_AMT_ANNUITY_MEAN": "Prev. loan annuity",
    "PREV_CREDIT_TO_APPLICATION": "Prev. credit ÷ requested",
    "EXT_SOURCE_1": "External credit score 1",
    "NAME_EDUCATION_TYPE": "Education",
    "BUREAU_AMT_MAX_OVERDUE": "Bureau max overdue amount",
    "DOWN_PAYMENT_RATIO": "Down payment ratio",
    "GOODS_CREDIT_DIFF": "Goods price − credit",
    "AMT_ANNUITY": "Loan annuity",
    "CREDIT_INCOME_RATIO": "Credit ÷ income",
    "ANNUITY_INCOME_RATIO": "Annuity ÷ income",
    "AGE_YEARS": "Age (years)",
    "EXT_SOURCE_2": "External credit score 2",
    "EXT_SOURCE_3": "External credit score 3",
}


def label(f: str) -> str:
    return FEATURE_LABELS.get(f, f.replace("_", " ").title())


@st.cache_data
def load_data() -> dict:
    with open(OUTPUTS / "metrics.json") as f:
        metrics = json.load(f)
    with open(OUTPUTS / "shap_meta.json") as f:
        shap_meta = json.load(f)
    return {
        "metrics": metrics,
        "shap_meta": shap_meta,
        "holdout": pd.read_csv(TABLES / "holdout_pd.csv"),
        "explain": pd.read_csv(TABLES / "app_explain_sample.csv"),
        "bands": pd.read_csv(TABLES / "risk_bands.csv"),
        "comparison": pd.read_csv(TABLES / "model_comparison.csv"),
        "folds": pd.read_csv(TABLES / "cv_folds.csv"),
        "decision": pd.read_csv(TABLES / "decision_curve.csv"),
        "segments": pd.read_csv(TABLES / "segment_default_rates.csv"),
        "shap_imp": pd.read_csv(TABLES / "shap_importance.csv"),
    }


D = load_data()
M = D["metrics"]
H = D["holdout"]
_de = D["bands"].loc[D["bands"]["risk_band"].str[0].isin(["D", "E"])]
DE_SHARE = float(_de["share_of_applicants_pct"].sum())
DE_DEFAULTS = float(_de["share_of_defaults_captured_pct"].sum())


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


def pd_to_score(p):
    p = np.clip(np.asarray(p, dtype=float), 1e-6, 1 - 1e-6)
    return 600 - (20 / np.log(2)) * np.log((p / (1 - p)) / (1 / 50))


PLOT_LAYOUT = dict(
    paper_bgcolor="rgba(0,0,0,0)",
    plot_bgcolor="rgba(0,0,0,0)",
    font=dict(family="system-ui, -apple-system, Segoe UI, sans-serif", color=SLATE, size=12),
    margin=dict(l=10, r=10, t=46, b=10),
    hoverlabel=dict(bgcolor="white", font_size=12, font_family="system-ui"),
    legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="left", x=0),
)


# =====================================================================
# Sidebar
# =====================================================================
with st.sidebar:
    st.markdown("## 🏦 Credit Risk Lab")
    st.caption("Project 03 · Data Scientist portfolio")
    st.markdown(
        '<span class="pill pill-teal">LightGBM</span>'
        '<span class="pill pill-amber">SHAP</span>'
        '<span class="pill pill-coral">Scorecard</span>',
        unsafe_allow_html=True,
    )
    st.markdown("---")
    page = st.radio(
        "Navigate",
        ["Overview", "Model Performance", "Risk Bands & Scorecard", "Explainability (SHAP)", "Decision Simulator", "Methodology"],
        label_visibility="collapsed",
    )
    st.markdown("---")
    st.markdown(
        f"**Dataset**  \nHome Credit Default Risk  \n\n"
        f"**Applications**  \n{M['dataset']['applications']:,}  \n\n"
        f"**Features**  \n{M['dataset']['features']}  \n\n"
        f"**Default rate**  \n{M['dataset']['default_rate_pct']:.2f}%  \n\n"
        f"**Holdout AUC**  \n{M['models']['lgbm_calibrated']['holdout_auc']:.4f}"
    )
    st.caption("Built by Priyanshu Dubey · Data Analyst / Data Scientist")


# =====================================================================
# Page 1 — Overview
# =====================================================================
if page == "Overview":
    st.markdown('<div class="hero-title">Credit Default Risk: Explainable Scorecard & Decision Simulator</div>', unsafe_allow_html=True)
    st.markdown(
        '<div class="hero-sub">Can we predict which loan applicants will default — and turn that prediction into a score, '
        'a reason, and a rupee-and-risk decision a credit team can defend? Built on 307,511 Home Credit applications '
        'with 171 engineered features from application, bureau and previous-loan history.</div>',
        unsafe_allow_html=True,
    )

    ds, mo, cal, dec = M["dataset"], M["models"], M["calibration"], M["decision_defaults"]
    cols = st.columns(4)
    kpi(cols[0], "Holdout ROC-AUC", f"{mo['lgbm_calibrated']['holdout_auc']:.3f}",
        f"KS {mo['lgbm_calibrated']['holdout_ks']:.3f} · logistic baseline {mo['logreg']['holdout_auc']:.3f}")
    kpi(cols[1], "PR-AUC vs base rate", f"{mo['lgbm_calibrated']['holdout_pr_auc']:.3f}",
        f"{mo['lgbm_calibrated']['holdout_pr_auc'] / (ds['default_rate_pct'] / 100):.1f}× the 8.1% base rate (random = 0.081)")
    kpi(cols[2], "Approval at 12% PD", f"{dec['at_12pct']['approval_rate_pct']:.1f}%",
        f"Bad rate {dec['at_12pct']['bad_rate_approved_pct']:.1f}% · profit {dec['at_12pct']['expected_profit_per_1000']:.0f}× principal", danger=True)
    kpi(cols[3], "Defaults from bands D + E", f"{DE_DEFAULTS:.0f}%",
        f"{DE_SHARE:.1f}% of applicants produce {DE_DEFAULTS:.0f}% of defaults", danger=True)

    c1, c2 = st.columns([1.25, 1])
    with c1:
        st.markdown("#### The score separates good borrowers from defaulters")
        fig = go.Figure()
        good = H.loc[H["TARGET"] == 0, "score"]
        bad = H.loc[H["TARGET"] == 1, "score"]
        bins = dict(start=460, end=670, size=8)
        fig.add_trace(go.Histogram(x=good, xbins=bins, histnorm="probability density", name="Good borrowers (repaid)",
                                   marker_color=AQUA, opacity=0.7))
        fig.add_trace(go.Histogram(x=bad, xbins=bins, histnorm="probability density", name="Defaulters",
                                   marker_color=CORAL, opacity=0.65))
        edges = [float(pd_to_score(hi)) for _, _, hi in [("A", 0, 0.04), ("B", 0.04, 0.08), ("C", 0.08, 0.15), ("D", 0.15, 0.30)]]
        for e in edges:
            fig.add_vline(x=e, line_dash="dash", line_color=NAVY, opacity=0.45)
        band_centres = [(500, "E"), ((edges[3] + edges[2]) / 2, "D"), ((edges[2] + edges[1]) / 2, "C"),
                        ((edges[1] + edges[0]) / 2, "B"), (628, "A")]
        for bx, bl in band_centres:
            fig.add_annotation(x=bx, y=1.03, yref="y domain", text=bl, showarrow=False,
                               font=dict(size=14, color=NAVY, family="system-ui"), xanchor="center")
        fig.update_layout(**PLOT_LAYOUT, height=380, barmode="overlay", bargap=0.05,
                          xaxis=dict(title="Credit score (higher = safer)", gridcolor=GRID, range=[465, 670]),
                          yaxis=dict(title="Density", gridcolor=GRID, zeroline=False))
        st.plotly_chart(fig, width="stretch")
        st.caption("Holdout set (61,503 applications). Score = 600 − 28.85 × ln(odds) — every 20 points halves the odds of default. "
                   "Dashed lines mark the A–E band cut-offs (PD 4% / 8% / 15% / 30%).")
    with c2:
        st.markdown("#### What the model learned")
        top = M["shap"]["top_features"][:6]
        fig = go.Figure(go.Bar(
            x=[t["mean_abs_shap"] for t in top][::-1],
            y=[label(t["feature"]) for t in top][::-1],
            orientation="h", marker_color=[TEAL] * len(top),
            text=[f"{t['share_pct']:.1f}%" for t in top][::-1], textposition="outside",
            hovertemplate="%{y}<br>Mean |SHAP| %{x:.3f}<extra></extra>",
        ))
        fig.update_layout(**PLOT_LAYOUT, height=380, showlegend=False,
                          xaxis=dict(title="Mean |SHAP| (log-odds)", gridcolor=GRID, tickangle=0,
                                     range=[0, max(t["mean_abs_shap"] for t in top) * 1.85]),
                          yaxis=dict(title="", automargin=True))
        st.plotly_chart(fig, width="stretch")
        st.caption("Global feature importance from 3,000 holdout applicants. External credit scores dominate — "
                   "affordability (loan term, annuity) and stability follow.")

    st.markdown("#### The three things this project proves")
    c1, c2, c3 = st.columns(3)
    with c1:
        pr = mo["lgbm_calibrated"]["holdout_pr_auc"]
        base = ds["default_rate_pct"] / 100
        insight(f"<b>1 · Ranking works.</b> Holdout AUC <b>{mo['lgbm_calibrated']['holdout_auc']:.3f}</b> and KS <b>{mo['lgbm_calibrated']['holdout_ks']:.3f}</b> beat a logistic-regression scorecard (AUC {mo['logreg']['holdout_auc']:.3f}) by <b>+{mo['auc_lift_vs_logreg']*100:.1f} pp</b>. "
                f"PR-AUC {pr:.3f} is <b>{(pr - base) / (1 - base) * 100:.0f}% of the way</b> from the 8.1% base rate to perfect.")
    with c2:
        insight(f"<b>2 · Probabilities are real.</b> Isotonic calibration on out-of-fold predictions gives a mean predicted PD of <b>{cal['mean_predicted_pd_calibrated_pct']:.2f}%</b> vs an actual <b>{cal['actual_default_rate_holdout_pct']:.2f}%</b>. "
                f"Band A predicts 2.1% and delivers 2.1%; band E predicts 40.3% and delivers 41.7%. That is what makes a PD usable for money decisions.")
    with c3:
        insight(f"<b>3 · Decisions change.</b> With a 12% margin and 60% LGD, break-even is a <b>{dec['breakeven_pd_pct']:.1f}% PD</b>. Approving at a 12% cut-off approves <b>{dec['at_12pct']['approval_rate_pct']:.0f}%</b> of applicants with a <b>{dec['at_12pct']['bad_rate_approved_pct']:.1f}%</b> bad rate; the profit curve is almost flat out to the break-even cut-off — "
                f"a conservative policy costs very little profit ({dec['at_12pct']['expected_profit_per_1000']:.1f} vs {dec['profit_maximising_expected_profit_per_1000']:.1f} per 1,000 applications).", danger=True)

    st.markdown("##### How to use this dashboard")
    st.markdown(
        """
        - **Model Performance** — ROC / PR curves, calibration, 5-fold CV, and how LightGBM compares to the logistic baseline.
        - **Risk Bands & Scorecard** — the A–E scorecard: who lands where, and whether predicted PD matches actual defaults.
        - **Explainability (SHAP)** — what drives the model overall, and why one specific applicant got their score.
        - **Decision Simulator** — change the approval cut-off, margin or loss-given-default and watch approval rate, bad rate and profit move.
        - **Methodology** — joins, cleaning, validation design, definitions and limitations.
        """
    )


# =====================================================================
# Page 2 — Model Performance
# =====================================================================
elif page == "Model Performance":
    st.markdown("## Model Performance")
    st.markdown(
        '<div class="hero-sub">One model is chosen by out-of-sample performance, not by the best-looking training number. '
        'A logistic-regression scorecard is the benchmark; LightGBM has to earn its extra complexity.</div>',
        unsafe_allow_html=True,
    )

    mo, ds, cal = M["models"], M["dataset"], M["calibration"]
    cols = st.columns(4)
    kpi(cols[0], "LightGBM holdout AUC", f"{mo['lgbm_calibrated']['holdout_auc']:.4f}", f"5-fold CV AUC {mo['cv_auc_mean']:.4f} ± {mo['cv_auc_std']:.4f}")
    kpi(cols[1], "KS statistic", f"{mo['lgbm_calibrated']['holdout_ks']:.3f}", "Max separation of defaulters vs good borrowers")
    kpi(cols[2], "PR-AUC", f"{mo['lgbm_calibrated']['holdout_pr_auc']:.4f}", f"Base rate {ds['default_rate_pct']:.2f}% · ±random = 0.081")
    kpi(cols[3], "Brier score", f"{mo['lgbm_calibrated']['holdout_brier']:.4f}", f"Calibration error {cal['mean_abs_calibration_error_calibrated_pct']:.2f}%")

    st.markdown("#### The honest model comparison")
    comp = D["comparison"].rename(columns={
        "model": "Model", "holdout_auc": "Holdout AUC", "holdout_pr_auc": "Holdout PR-AUC",
        "holdout_ks": "KS", "holdout_brier": "Brier", "cv_auc_mean": "CV AUC (mean)", "cv_auc_std": "CV AUC (std)",
    })
    st.dataframe(comp, hide_index=True, width="stretch")
    st.caption("Logistic baseline: median imputation + standardisation + one-hot encoding → L2 logistic regression. "
               "LightGBM: same features, native missing-value handling and categoricals, early stopping on each CV fold. "
               "Calibration (isotonic) is fitted on out-of-fold training predictions only — the holdout is never touched.")

    c1, c2 = st.columns(2)
    with c1:
        st.markdown("##### ROC curve")
        # LightGBM calibrated from holdout_pd; logistic baseline recomputed approximately is not stored, so show calibrated only + note.
        fpr, tpr, _ = roc_curve(H["TARGET"], H["pd_calibrated"])
        fig = go.Figure()
        fig.add_trace(go.Scatter(x=fpr, y=tpr, mode="lines", name=f"LightGBM calibrated · AUC {mo['lgbm_calibrated']['holdout_auc']:.4f}",
                                 line=dict(color=TEAL, width=3)))
        fig.add_trace(go.Scatter(x=[0, 1], y=[0, 1], mode="lines", name="Random", line=dict(color=SLATE, dash="dot", width=1)))
        fig.update_layout(**PLOT_LAYOUT, height=380, xaxis=dict(title="False positive rate", gridcolor=GRID, range=[0, 1]),
                          yaxis=dict(title="True positive rate (defaults captured)", gridcolor=GRID, range=[0, 1]))
        st.plotly_chart(fig, width="stretch")
        st.caption("Static version with both models is in README / outputs/figures/02_roc_curves.png.")
    with c2:
        st.markdown("##### Precision–recall curve")
        prec, rec, _ = precision_recall_curve(H["TARGET"], H["pd_calibrated"])
        ap = average_precision_score(H["TARGET"], H["pd_calibrated"])
        fig = go.Figure()
        fig.add_trace(go.Scatter(x=rec, y=prec, mode="lines", name=f"LightGBM · AP {ap:.4f}", line=dict(color=TEAL, width=3),
                                 fill="tozeroy", fillcolor="rgba(95,183,178,0.18)"))
        fig.add_hline(y=ds["default_rate_pct"] / 100, line_dash="dot", line_color=SLATE,
                      annotation_text=f"Base rate {ds['default_rate_pct']:.1f}%", annotation_position="top right")
        fig.update_layout(**PLOT_LAYOUT, height=380, xaxis=dict(title="Recall (share of defaults captured)", gridcolor=GRID, range=[0, 1]),
                          yaxis=dict(title="Precision (share of flagged who default)", gridcolor=GRID))
        st.plotly_chart(fig, width="stretch")
        st.caption("With an 8% base rate, PR-AUC is the more honest headline than ROC-AUC — it shows how much better than a coin flip you are at finding defaults.")

    c1, c2 = st.columns([1.1, 1])
    with c1:
        st.markdown("##### Calibration on holdout")
        frac, mean_pred = calibration_curve(H["TARGET"], H["pd_calibrated"], n_bins=12, strategy="quantile")
        fig = go.Figure()
        fig.add_trace(go.Scatter(x=[0, 1], y=[0, 1], mode="lines", name="Perfect calibration", line=dict(color=SLATE, dash="dot", width=1)))
        fig.add_trace(go.Scatter(x=mean_pred, y=frac, mode="lines+markers", name="LightGBM (isotonic-calibrated)",
                                 line=dict(color=TEAL, width=3), marker=dict(size=7)))
        fig.update_layout(**PLOT_LAYOUT, height=360, xaxis=dict(title="Predicted PD", gridcolor=GRID, range=[0, 0.45]),
                          yaxis=dict(title="Actual default rate", gridcolor=GRID, range=[0, 0.45]))
        st.plotly_chart(fig, width="stretch")
    with c2:
        st.markdown("##### 5-fold stratified CV (train only)")
        folds = D["folds"].copy()
        folds.insert(0, "Fold", ["Fold " + str(i) for i in range(1, len(folds) + 1)])
        folds = folds.rename(columns={"train_rows": "Train rows", "valid_rows": "Valid rows", "best_iteration": "Best iteration",
                                      "valid_auc": "Valid AUC", "oof_auc_full": "OOF AUC (all folds)"})
        folds["Train rows"] = folds["Train rows"].map("{:,}".format)
        folds["Valid rows"] = folds["Valid rows"].map("{:,}".format)
        st.dataframe(folds, hide_index=True, width="stretch")
        st.caption("Each fold early-stops on its own validation AUC. The fold-to-fold spread is tiny "
                   f"({mo['cv_auc_std']:.4f}), which says the result is not a lucky split.")
    insight(f"<b>Why is LightGBM only ~1.8 AUC points better than logistic regression?</b> Because the signal in credit data is largely "
            "additive and the external credit scores carry most of it — a linear model already gets 0.763. But the gap is real and consistent across folds, "
            "and the GBM captures the nonlinearities: very long loan terms, missing bureau history, and the interaction between credit score and affordability.")
    insight("<b>Calibration honesty:</b> the raw gradient-boosting probabilities were already well calibrated (Brier 0.06612 raw vs 0.06614 isotonic). "
            "Isotonic calibration buys a more reliable tail and an enforced monotonic score-to-PD mapping, at the cost of a tiny AUC drop from ties. "
            "I report both, and use the calibrated PD only where a probability is used as money (band PDs and the decision simulator).", danger=True)


# =====================================================================
# Page 3 — Risk Bands & Scorecard
# =====================================================================
elif page == "Risk Bands & Scorecard":
    st.markdown("## Risk Bands & Scorecard")
    st.markdown(
        '<div class="hero-sub">A scorecard is how risk reaches a credit officer: a score, a band and an expected loss. '
        'Each band below is defined by predicted PD on the holdout set, then checked against what actually happened.</div>',
        unsafe_allow_html=True,
    )

    bands = D["bands"].copy()
    dec = M["decision_defaults"]
    sc = M["scorecard"]
    cols = st.columns(4)
    kpi(cols[0], "Score scale", f"{sc['base_score']} base", f"PDO {sc['pdo']:.0f} pts · {sc['base_odds_good_to_bad']:.0f}:1 good:bad at base")
    kpi(cols[1], "Score at 12% PD", f"{sc['score_cutoff_at_12pct_pd']:.0f}", "Approval cut-off used in the default policy")
    kpi(cols[2], "Riskiest 15% of applicants", f"{DE_SHARE:.1f}%",
        f"produce {DE_DEFAULTS:.0f}% of all defaults", danger=True)
    kpi(cols[3], "Band E actual default rate", f"{bands.loc[bands['risk_band'].str.startswith('E'), 'actual_default_rate_pct'].iloc[0]:.1f}%",
        "Predicted 40.3% — calibration holds in the tail", danger=True)

    st.markdown("#### The five bands — predicted vs actual")
    fig = go.Figure()
    fig.add_trace(go.Bar(x=bands["risk_band"], y=bands["avg_predicted_pd_pct"], name="Average predicted PD",
                         marker_color=AQUA, text=[f"{v:.1f}%" for v in bands["avg_predicted_pd_pct"]], textposition="outside"))
    fig.add_trace(go.Bar(x=bands["risk_band"], y=bands["actual_default_rate_pct"], name="Actual default rate",
                         marker_color=CORAL, text=[f"{v:.1f}%" for v in bands["actual_default_rate_pct"]], textposition="outside"))
    fig.update_layout(**PLOT_LAYOUT, height=380, barmode="group",
                      xaxis=dict(title="Risk band (by calibrated PD)", showgrid=False),
                      yaxis=dict(title="Default rate (%)", gridcolor=GRID, ticksuffix="%", range=[0, 55]))
    st.plotly_chart(fig, width="stretch")

    disp = bands.rename(columns={
        "risk_band": "Risk band", "applicants": "Applicants", "share_of_applicants_pct": "Share of applicants (%)",
        "defaults": "Defaults", "share_of_defaults_captured_pct": "Share of defaults (%)",
        "actual_default_rate_pct": "Actual default rate (%)", "avg_predicted_pd_pct": "Predicted PD (%)",
        "avg_score": "Avg score", "approved_share_pct": "Approved at 12% cut-off (%)",
    })
    st.dataframe(
        disp.style.format({
            "Applicants": "{:,.0f}", "Share of applicants (%)": "{:.1f}", "Defaults": "{:,.0f}",
            "Share of defaults (%)": "{:.1f}", "Actual default rate (%)": "{:.2f}", "Predicted PD (%)": "{:.2f}",
            "Avg score": "{:.0f}", "Approved at 12% cut-off (%)": "{:.1f}",
        }),
        hide_index=True, width="stretch",
    )
    st.caption("Holdout set (61,503 applications). Bands: A <4% PD · B 4–8% · C 8–15% · D 15–30% · E >30%. "
               "‘Approved at 12%’ is the share of each band that would pass an approve-if-PD ≤ 12% policy — band C is split by design.")

    c1, c2 = st.columns(2)
    with c1:
        st.markdown("#### How the score is built")
        st.markdown(
            f"""
<div class="method-card">
<b>Score formula</b><br>
<code>score = 600 − (20 / ln 2) × ln( odds_bad / (1/50) )</code><br><br>
At a 2% default probability (50:1 good:bad odds) the score is <b>600</b>. Every doubling of default odds costs <b>20 points</b>.
<br><br>
<b>Worked example:</b> an applicant with PD = 8% has odds = 0.087. Relative to the base 0.02 that is 4.35× → ln = 1.47 → score = 600 − 42.4 = <b>558</b>, right on the B/C boundary.
</div>
""",
            unsafe_allow_html=True,
        )
        edge_rows = [("A / B boundary", 0.04), ("B / C boundary", 0.08), ("C / D boundary", 0.15), ("D / E boundary", 0.30)]
        st.dataframe(pd.DataFrame({
            "Band boundary": [r[0] for r in edge_rows],
            "PD (%)": [f"{100 * r[1]:.0f}%" for r in edge_rows],
            "Score": [f"{float(pd_to_score(r[1])):.0f}" for r in edge_rows],
            "Meaning": [
                "Up to 4 in 100 applicants like this default",
                "8 in 100",
                "15 in 100",
                "30 in 100",
            ],
        }), hide_index=True, width="stretch")
    with c2:
        st.markdown("#### Segment defaults (holdout)")
        seg = D["segments"]
        dim_pick = st.selectbox("Split by", ["Age band", "Education", "Income band", "Contract type", "External score band"])
        dim_map = {"Age band": "AGE_BAND", "Education": "EDUCATION", "Income band": "INCOME_BAND",
                   "Contract type": "CONTRACT", "External score band": "EXT_SOURCE_BAND"}
        dim_key = dim_map[dim_pick]
        sg = seg.loc[seg["dimension"] == dim_key].sort_values("default_rate_pct", ascending=False)
        fig = go.Figure(go.Bar(
            x=sg["default_rate_pct"], y=sg["segment_value"].str.replace("_", " "), orientation="h",
            marker_color=TEAL, text=[f"{v:.1f}%  ({n:,})" for v, n in zip(sg["default_rate_pct"], sg["applicants"])],
            textposition="outside", hovertemplate="%{y}<br>%{x:.1f}% default<extra></extra>",
        ))
        fig.add_vline(x=M["dataset"]["default_rate_pct"], line_dash="dash", line_color=SLATE,
                      annotation_text=f"Avg {M['dataset']['default_rate_pct']:.1f}%", annotation_position="top right")
        fig.update_layout(**PLOT_LAYOUT, height=360, showlegend=False,
                          xaxis=dict(title="Actual default rate (%)", gridcolor=GRID, ticksuffix="%",
                                     range=[0, max(14, sg["default_rate_pct"].max() * 1.5)]),
                          yaxis=dict(autorange="reversed", title="", automargin=True))
        st.plotly_chart(fig, width="stretch")
        st.caption("Holdout actual default rate by segment. Full table: outputs/tables/segment_default_rates.csv.")
        st.markdown(
            f"**Highest-risk age band:** {M['segments']['highest_default_age_band']['segment_value']} "
            f"({M['segments']['highest_default_age_band']['default_rate_pct']:.1f}% default). "
            f"**Lowest-risk:** {M['segments']['lowest_default_age_band']['segment_value']} "
            f"({M['segments']['lowest_default_age_band']['default_rate_pct']:.1f}%). "
            "The model already captures age and education through the external scores, so these are descriptive, not the model itself."
        )
    insight(f"<b>How to use bands operationally:</b> approve A and B automatically at the 12% policy; hold C for manual review (11% actual default, 18% of applicants, 24% of defaults); "
            f"decline D and E unless the loan is secured or the price is raised. Pricing the risk instead of declining is the next step — "
            f"the break-even PD at a 12% margin and 60% LGD is {dec['breakeven_pd_pct']:.1f}%, so bands D and above need a higher rate or collateral to be profitable.")


# =====================================================================
# Page 4 — Explainability (SHAP)
# =====================================================================
elif page == "Explainability (SHAP)":
    st.markdown("## Explainability (SHAP)")
    st.markdown(
        '<div class="hero-sub">A model that declines a real person has to say why. SHAP splits each prediction into additive '
        'contributions per feature — global importance tells you what drives the portfolio, local SHAP tells you why one applicant scored what they did.</div>',
        unsafe_allow_html=True,
    )

    shap_meta = D["shap_meta"]
    shap_imp = D["shap_imp"]

    c1, c2 = st.columns([1.15, 1])
    with c1:
        st.markdown("#### Global: what drives the model")
        top = shap_imp.head(12).copy()
        fig = go.Figure(go.Bar(
            x=top["mean_abs_shap"][::-1], y=[label(f) for f in top["feature"]][::-1], orientation="h",
            marker_color=[CORAL if f.startswith("EXT_SOURCE") else TEAL for f in top["feature"]][::-1],
            text=[f"{v:.3f} · {s:.1f}%" for v, s in zip(top["mean_abs_shap"][::-1], top["share_pct"][::-1])],
            textposition="outside", hovertemplate="%{y}<br>Mean |SHAP| %{x:.3f}<extra></extra>",
        ))
        fig.update_layout(**PLOT_LAYOUT, height=430, showlegend=False,
                          xaxis=dict(title="Mean |SHAP| (log-odds)", gridcolor=GRID, range=[0, top["mean_abs_shap"].max() * 1.62]),
                          yaxis=dict(title="", automargin=True))
        st.plotly_chart(fig, width="stretch")
        st.caption("TreeSHAP on 3,000 holdout applicants (stratified to keep the 8% default rate). Red = external credit score. "
                   "EXT_SOURCE_MEAN alone carries 15% of total SHAP magnitude.")
    with c2:
        st.markdown("#### How to read SHAP")
        st.markdown(
            f"""
<div class="method-card">
Each applicant's prediction starts at the model's <b>base value</b> — the average log-odds of default:
<b>{shap_meta['base_value_logodds']:.3f}</b> (a PD of <b>{100*shap_meta['base_pd']:.1f}%</b>).
<br><br>
Every feature then pushes the prediction up (more risk, <span style="color:#D95D39"><b>coral</b></span>) or down
(less risk, <span style="color:#0E7C86"><b>teal</b></span>). The contributions add up to the final log-odds.
<br><br>
Intuition: SHAP is a fair-credit attribution — each feature gets the average credit it deserves across all orderings of features.
</div>
""",
            unsafe_allow_html=True,
        )
        insight("<b>What it shows:</b> the model behaves like a credit analyst. It leans heavily on external credit scores, then on affordability "
                "(term, annuity), employment stability, and prior bureau behaviour. It does <i>not</i> build its decision on the protected attributes directly — "
                "but gender and education do carry signal, so a production model would need a fairness audit and probably a drop-protected-features retrain.")

    st.markdown("#### Local: why did this applicant get this score?")
    exp = D["explain"]
    f1, f2, f3 = st.columns([1, 1, 1.3])
    with f1:
        band_choice = st.selectbox("Filter by risk band", ["All bands"] + sorted(exp["risk_band"].unique().tolist()))
    with f2:
        outcome_choice = st.selectbox("Filter by actual outcome", ["All outcomes", "Repaid (0)", "Defaulted (1)"])
    sub = exp.copy()
    if band_choice != "All bands":
        sub = sub[sub["risk_band"] == band_choice]
    if outcome_choice == "Repaid (0)":
        sub = sub[sub["TARGET"] == 0]
    elif outcome_choice == "Defaulted (1)":
        sub = sub[sub["TARGET"] == 1]
    sub = sub.sort_values("pd_calibrated", ascending=False).head(120)
    with f3:
        if len(sub) == 0:
            st.warning("No applicants match those filters.")
            chosen_id = None
        else:
            options = [f"{int(r.SK_ID_CURR)} · PD {100*r.pd_calibrated:.1f}% · {'Defaulted' if r.TARGET == 1 else 'Repaid'}"
                       for r in sub.itertuples()]
            pick = st.selectbox("Pick an applicant (top 120 riskiest in filter)", options)
            chosen_id = int(pick.split(" ")[0])

    if chosen_id is not None and len(sub) > 0:
        row = exp.loc[exp["SK_ID_CURR"] == chosen_id].iloc[0]
        top_feats = shap_meta["top_features"]
        contrib = pd.DataFrame({
            "feature": top_feats,
            "label": [label(f) for f in top_feats],
            "value": [row[f"fv_{f}"] for f in top_feats],
            "shap": [float(row[f"sv_{f}"]) for f in top_feats],
        }).sort_values("shap")

        def _fmt_val(v) -> str:
            if pd.isna(v):
                return "—"
            if isinstance(v, (int, float, np.integer, np.floating)):
                return f"{float(v):,.2f}"
            return str(v)

        contrib["value_str"] = [_fmt_val(v) for v in contrib["value"]]

        k1, k2, k3, k4 = st.columns(4)
        kpi(k1, "Predicted PD", f"{100*row['pd_calibrated']:.1f}%", f"Score {row['score']:.0f}")
        kpi(k2, "Risk band", str(row["risk_band"]), "Decision at 12% cut-off: " + ("Approve" if row["pd_calibrated"] <= 0.12 else "Decline"))
        kpi(k3, "Actual outcome", "Defaulted" if int(row["TARGET"]) == 1 else "Repaid", "Observed in the holdout — not known at decision time", danger=bool(int(row["TARGET"]) == 1))
        kpi(k4, "Net SHAP (top 12)", f"{contrib['shap'].sum():+.2f}", f"Base log-odds {shap_meta['base_value_logodds']:.2f} → contributions shift risk")

        colors = [CORAL if v > 0 else TEAL for v in contrib["shap"]]
        fig = go.Figure(go.Bar(
            x=contrib["shap"], y=contrib["label"], orientation="h", marker_color=colors,
            text=[f"{v:+.3f}  ·  {val}" for v, val in zip(contrib["shap"], contrib["value_str"])],
            textposition="outside", hovertemplate="%{y}<br>SHAP %{x:+.3f} (log-odds)<extra></extra>",
        ))
        fig.add_vline(x=0, line_color=NAVY, line_width=1)
        span = max(0.25, contrib["shap"].abs().max() * 1.9)
        fig.update_layout(**PLOT_LAYOUT, height=460, showlegend=False,
                          xaxis=dict(title="SHAP contribution to log-odds of default  (← lowers risk | raises risk →)",
                                     gridcolor=GRID, range=[-span, span], zeroline=False),
                          yaxis=dict(title="", automargin=True))
        fig.update_traces(cliponaxis=False)
        st.plotly_chart(fig, width="stretch")
        st.caption("Top 12 features by global importance; values shown next to each bar are the applicant's raw feature values "
                   "(blank = missing). SHAP values are additive on the log-odds scale; the displayed sum covers these 12 features only.")
        with st.expander("Show applicant's feature values for these 12 drivers"):
            st.dataframe(contrib[["label", "value_str", "shap"]].rename(columns={"label": "Feature", "value_str": "Applicant value", "shap": "SHAP (log-odds)"}),
                         hide_index=True, width="stretch")


# =====================================================================
# Page 5 — Decision Simulator
# =====================================================================
elif page == "Decision Simulator":
    st.markdown("## Decision Simulator")
    st.markdown(
        '<div class="hero-sub">A PD only matters through the decision it changes. Set the approval cut-off, the margin and the loss-given-default, '
        'and see approval rate, bad rate among approved and expected profit on the 61,503 holdout applications move together.</div>',
        unsafe_allow_html=True,
    )

    ds = M["dataset"]
    c1, c2, c3 = st.columns(3)
    with c1:
        threshold = st.slider("Approve if predicted PD ≤", 0.01, 0.50, 0.12, step=0.01, format="%.2f")
    with c2:
        margin = st.slider("Margin per performing loan (% of principal)", 0.04, 0.30, 0.12, step=0.01, format="%.2f")
    with c3:
        lgd = st.slider("Loss given default (% of principal)", 0.20, 1.00, 0.60, step=0.05, format="%.2f")

    y = H["TARGET"].to_numpy()
    p = H["pd_calibrated"].to_numpy()
    n = len(H)

    appr = p <= threshold
    n_appr = int(appr.sum())
    approval_rate = n_appr / n
    bad_rate = y[appr].mean() if n_appr else 0.0
    exp_loan = ((1 - p[appr]) * margin - p[appr] * lgd).mean() if n_appr else 0.0
    real_loan = ((1 - y[appr]) * margin - y[appr] * lgd).mean() if n_appr else 0.0
    exp_port = 1000 * approval_rate * exp_loan
    real_port = 1000 * approval_rate * real_loan
    breakeven = margin / (margin + lgd)

    # Approve-all baseline
    exp_all = ((1 - p) * margin - p * lgd).mean()
    real_all = ((1 - y) * margin - y * lgd).mean()
    exp_all_port = 1000 * exp_all

    cols = st.columns(4)
    kpi(cols[0], "Approval rate", f"{100*approval_rate:.1f}%", f"{n_appr:,} of {n:,} holdout applicants")
    kpi(cols[1], "Bad rate among approved", f"{100*bad_rate:.2f}%", f"{int(y[appr].sum()):,} defaults approved · captures {100*y[appr].sum()/y.sum():.0f}% of all defaults", danger=True)
    kpi(cols[2], "Expected profit / 1,000 applications", f"{exp_port:.1f}×", "× average loan principal (calibrated PD)")
    kpi(cols[3], "Realised profit / 1,000 applications", f"{real_port:.1f}×", "actual holdout outcomes · LGD applied to defaults")

    st.markdown("#### The profit curve under your assumptions")
    grid = np.round(np.arange(0.01, 0.501, 0.01), 2)
    rows = []
    for t in grid:
        a = p <= t
        if a.sum() == 0:
            continue
        el = ((1 - p[a]) * margin - p[a] * lgd).mean()
        rl = ((1 - y[a]) * margin - y[a] * lgd).mean()
        ar = a.mean()
        rows.append({"threshold": t, "approval_rate": 100 * ar, "bad_rate": 100 * y[a].mean(),
                     "exp_port": 1000 * ar * el, "real_port": 1000 * ar * rl})
    curve = pd.DataFrame(rows)
    best = curve.loc[curve["exp_port"].idxmax()]

    fig = go.Figure()
    fig.add_trace(go.Scatter(x=curve["threshold"] * 100, y=curve["exp_port"], mode="lines", name="Expected (calibrated PD)",
                             line=dict(color=TEAL, width=3)))
    fig.add_trace(go.Scatter(x=curve["threshold"] * 100, y=curve["real_port"], mode="lines", name="Realised (actual defaults)",
                             line=dict(color=AMBER, width=2, dash="dash")))
    fig.add_vline(x=threshold * 100, line_dash="dash", line_color=SLATE,
                  annotation_text=f"Your cut-off {threshold*100:.0f}%", annotation_position="top left")
    fig.add_vline(x=breakeven * 100, line_dash="dot", line_color=CORAL,
                  annotation_text=f"Break-even PD {breakeven*100:.1f}%", annotation_position="top right")
    fig.add_scatter(x=[threshold * 100], y=[exp_port], mode="markers", marker=dict(color=CORAL, size=11), name="Your policy", showlegend=False)
    fig.update_layout(**PLOT_LAYOUT, height=400,
                      xaxis=dict(title="Approve if predicted PD ≤ threshold (%)", gridcolor=GRID, ticksuffix="%", range=[0, 50]),
                      yaxis=dict(title="Profit per 1,000 applications (× avg loan principal)", gridcolor=GRID, automargin=True))
    st.plotly_chart(fig, width="stretch")

    st.markdown("##### Your policy vs two benchmarks")
    comp = pd.DataFrame({
        "Policy": ["Approve everyone", f"Your cut-off ({threshold*100:.0f}% PD)", f"Profit-maximising ({100*best['threshold']:.0f}% PD)"],
        "Approval rate": ["100.0%", f"{100*approval_rate:.1f}%", f"{best['approval_rate']:.1f}%"],
        "Bad rate among approved": [f"{100*y.mean():.2f}%", f"{100*bad_rate:.2f}%", f"{best['bad_rate']:.1f}%"],
        "Defaults captured": ["100.0%", f"{100*y[appr].sum()/y.sum():.1f}%", f"{100*y[p <= best['threshold']].sum()/y.sum():.1f}%"],
        "Expected profit / 1,000": [f"{exp_all_port:.1f}×", f"{exp_port:.1f}×", f"{best['exp_port']:.1f}×"],
        "Realised profit / 1,000": [f"{1000*real_all:.1f}×", f"{real_port:.1f}×", f"{best['real_port']:.1f}×"],
    })
    st.dataframe(comp, hide_index=True, width="stretch")
    st.caption("Profit is expressed in multiples of the average loan principal. ‘Approve everyone’ still earns money because the average "
               "applicant's PD (8.1%) is below the break-even PD — but it also approves applicants above break-even who destroy value, "
               "which is why the profit curve peaks at the break-even cut-off.")

    st.markdown("##### Risk-band economics under your assumptions")
    b = H.groupby("risk_band", observed=True).agg(
        applicants=("TARGET", "size"), actual_default_rate=("TARGET", "mean"), avg_pd=("pd_calibrated", "mean"),
    ).reindex(["A · Very low", "B · Low", "C · Moderate", "D · Elevated", "E · High"]).dropna(how="all")
    b["expected_profit_pct"] = ((1 - b["avg_pd"]) * margin - b["avg_pd"] * lgd) * 100
    b["action"] = np.where(b["expected_profit_pct"] > 0, "Profitable — approve or price", "Loss-making — decline or reprice")
    out = pd.DataFrame({
        "Band": b.index,
        "Applicants": b["applicants"].map("{:,.0f}".format),
        "Actual default": (100 * b["actual_default_rate"]).map("{:.1f}%".format),
        "Predicted PD": (100 * b["avg_pd"]).map("{:.1f}%".format),
        "Expected profit (% of principal)": b["expected_profit_pct"].map("{:+.2f}%".format),
        "Action": b["action"],
    })
    st.dataframe(out, hide_index=True, width="stretch")

    if threshold > breakeven:
        insight(f"<b>You are approving above break-even.</b> Your cut-off ({threshold*100:.0f}% PD) is above the break-even PD ({breakeven*100:.1f}%), "
                f"so loans approved between {breakeven*100:.1f}% and {threshold*100:.0f}% lose money on average. Profit is {exp_port:.1f}× vs {best['exp_port']:.1f}× at the optimum.", danger=True)
    elif threshold < breakeven - 0.06:
        insight(f"<b>You are leaving profitable loans on the table.</b> The break-even PD is {breakeven*100:.1f}% but your cut-off is {threshold*100:.0f}% — "
                f"you decline applicants who would earn more than they lose. Expected profit is {exp_port:.1f}× vs {best['exp_port']:.1f}× at the optimum. "
                f"The trade-off to discuss is risk appetite and capital, not just expected value.")
    else:
        insight(f"<b>Inside the profitable zone.</b> Your cut-off ({threshold*100:.0f}%) is below the {breakeven*100:.1f}% break-even PD, so every approved loan has positive expected value. "
                f"Each extra approval between your cut-off and the peak adds a little profit; beyond the break-even PD each one subtracts it. "
                f"Notice how flat the curve is: the choice between 8% and 16% is a risk-appetite decision, not a maths decision — and that is exactly the conversation a model should enable.")

    insight("<b>What this simulator is not:</b> a fully specified P&L. It ignores funding cost, capital requirements, prepayment, servicing cost, "
            "collections cost, and the fact that margin and LGD vary by product. It is a transparent decision layer — the same formula a credit committee would start from, "
            "parameterised so the business can argue with it.")


# =====================================================================
# Page 6 — Methodology
# =====================================================================
else:
    st.markdown("## Methodology")
    st.markdown('<div class="hero-sub">Everything an interviewer or reviewer needs to reproduce the numbers and poke holes in them.</div>', unsafe_allow_html=True)

    q = M["data_quality"]
    ds, cal, sc, dec = M["dataset"], M["calibration"], M["scorecard"], M["decision_defaults"]
    st.markdown("#### 1 · Data sources and joins")
    st.markdown(
        """
        Three Home Credit tables are joined at **application level** (`SK_ID_CURR`):
        - **`application_train`** — 307,511 applications, 122 columns: demographics, income, loan amount, annuity, external credit scores (EXT_SOURCE 1–3), building/housing flags and the **TARGET** (1 = default, 8.07%).
        - **`bureau`** — 1,716,428 prior credits at *other* lenders → aggregated to **20 features per applicant** (counts, active/closed, overdue amounts and days, credit-type mix, debt-to-credit, overdue ratio). Covers 85.7% of applicants.
        - **`previous_application`** — 1,670,214 previous Home Credit applications → aggregated to **17 features per applicant** (approval/refusal rates, amounts, annuity, term, days since last decision, credit-to-application, down-payment ratio). Covers 94.6%.

        The row-level tables are **aggregated to one row per customer before joining** — a raw join would multiply each application by hundreds of bureau rows. `bureau_balance`, `installments_payments`, `POS_CASH_balance` and `credit_card_balance` are deliberately excluded to keep the pipeline reproducible on a laptop in ~3 minutes.
        """
    )
    st.dataframe(pd.DataFrame({
        "Check": [
            "Raw applications", "Defaulters", "Sentinel DAYS_EMPLOYED = 365,243 (replaced with missing + flag)",
            "CODE_GENDER = XNA (treated as missing)", "Bureau rows → customers", "Bureau coverage",
            "Previous applications → customers", "Previous-application coverage",
            "Final feature table", "Model features after dropping ID and TARGET",
            "Columns with any missing value", "Top missing feature",
        ],
        "Value": [
            f"{q['raw_rows']:,}", f"{q['defaults']:,} ({q['target_default_rate_pct']:.2f}%)", f"{q['days_employed_sentinel']:,}",
            f"{q['gender_xna']}", f"{q['bureau']['rows']:,} → {q['bureau']['customers']:,}", f"{q['bureau']['coverage_pct']:.1f}%",
            f"{q['previous_application']['rows']:,} → {q['previous_application']['customers']:,}", f"{q['previous_application']['coverage_pct']:.1f}%",
            f"{q['final_rows']:,} rows × {q['final_columns']} cols", f"{ds['features']}",
            f"{q['columns_with_any_missing']}", f"{list(q['missing_top10_pct'].items())[0][0]} — {list(q['missing_top10_pct'].items())[0][1]:.1f}%",
        ],
    }), hide_index=True, width="stretch")

    st.markdown("#### 2 · Feature engineering")
    st.markdown(
        "- **Affordability ratios:** credit/income, annuity/income, credit term in months, income per person, goods price − credit, down-payment ratio.\n"
        "- **Stability:** age, years employed (with the sentinel removed), car age.\n"
        "- **External credit scores:** mean, minimum and count of available EXT_SOURCE 1–3 — mean alone is the single strongest feature (15.3% of SHAP magnitude).\n"
        "- **Bureau behaviour:** counts, overdue sums/max, days overdue, debt-to-credit, credit-type counts.\n"
        "- **Previous-application behaviour:** approval/refusal/cancel rates, amounts, annuity, term, days since last decision.\n"
        "- **Missingness is informative** — LightGBM handles NaN natively; the logistic baseline imputes the median and drops columns >60% missing."
    )

    st.markdown("#### 3 · Validation design")
    st.markdown(
        f"""
        - **Split:** stratified 80/20 train/holdout on TARGET (random_state {42}). Holdout is 61,503 applications with the same 8.07% default rate; it is used once, for final evaluation.
        - **Cross-validation (train only):** 5-fold stratified CV gives OOF AUC **{M['models']['cv_auc_mean']:.4f} ± {M['models']['cv_auc_std']:.4f}** — a tighter estimate than a single holdout and a check that the result is not a lucky split.
        - **Early stopping:** each fold early-stops on its own validation AUC (100-round patience); the final model uses the mean best iteration × 1.1 = **{M['models']['final_n_estimators']} trees** on 100% of the training set.
        - **Calibration without leakage:** isotonic regression is fitted on the 5-fold **out-of-fold** train predictions, then applied to the holdout. The holdout never influences the calibrator.
        - **No target leakage:** the TARGET only defines the label; all features are known at application time. The holdout IDs are stored separately and predictions are de-duplicated per SK_ID_CURR.
        """
    )

    st.markdown("#### 4 · Metrics — what each one means")
    st.dataframe(pd.DataFrame({
        "Metric": ["ROC-AUC", "KS statistic", "PR-AUC (average precision)", "Brier score", "Calibration error", "Approval / bad rate", "Profit per 1,000"],
        "What it measures": [
            "Probability the model ranks a random defaulter above a random good borrower (0.5 = random, 1 = perfect).",
            "Maximum gap between true-positive rate and false-positive rate along the ROC curve — the classic credit-risk separation measure.",
            "Precision–recall trade-off; the honest metric with an 8% base rate. Random = 0.081.",
            "Mean squared error of the predicted probability — rewards both ranking and calibration.",
            "Average gap between predicted PD and actual default rate across quantile bins (holdout).",
            "Operational outcome of a threshold: share approved, and how many of those default.",
            "Expected and realised profit per 1,000 applications, in multiples of average loan principal.",
        ],
    }), hide_index=True, width="stretch")

    st.markdown("#### 5 · Scorecard and decision formulas")
    st.markdown(
        f"""
        - **Score:** `score = {sc['base_score']} − ({sc['pdo']:.0f} / ln 2) × ln( odds_bad / (1/{sc['base_odds_good_to_bad']:.0f}) )`. At PD = 2% the score is 600; every {sc['pdo']:.0f} points doubles the odds of default. Higher = safer. PD → score cut-offs: 12% → **{sc['score_cutoff_at_12pct_pd']:.0f}**, 30% → **{sc['score_cutoff_at_30pct_pd']:.0f}**.
        - **Bands:** A <4% · B 4–8% · C 8–15% · D 15–30% · E >30% calibrated PD.
        - **Profit per approved loan (% of principal):** `(1 − PD) × margin − PD × LGD`. Defaults: margin 12%, LGD 60%.
        - **Break-even PD:** `margin / (margin + LGD)` = **{dec['breakeven_pd_pct']:.1f}%** at the default assumptions.
        - **Portfolio profit per 1,000 applications:** `1,000 × approval_rate × mean(profit per approved loan)` in multiples of the average loan principal.
        - **Expected profit** uses calibrated PD; **realised profit** uses the actual TARGET in the holdout — reported side by side to show the calibration is honest.
        """
    )

    st.markdown("#### 6 · Limitations (say these before the interviewer does)")
    st.markdown(
        """
        - **No cost data or currency.** The Home Credit dataset is anonymised; profit is expressed as a share of loan principal, not a real currency. Margins and LGD are assumptions.
        - **Only application + bureau + previous applications.** The behavioural tables (installments, POS/cash, credit card balances, bureau monthly balance) are excluded — a stronger model would use them (typical public AUC ~0.78–0.80 with full history).
        - **Observational, not a policy experiment.** Approval thresholds are a decision rule; we did not estimate the causal effect of approving or declining.
        - **Fairness is not audited here.** Gender, education and organisation type carry signal. A production model needs disparate-impact testing, protected-attribute removal/retraining and monitoring.
        - **Historic data (Home Credit 2016–2018).** Default definitions and applicant mix have changed since. The model is a method demonstration, not a deployable credit policy.
        - **Calibration is dataset-specific.** Isotonic regression maps score to PD on this population; drift or a new product mix requires recalibration and monitoring.
        - **No costs of false positives/negatives in the metric.** AUC treats all errors equally; the simulator and the approval decision are where the asymmetric costs enter.
        """
    )

    st.markdown("#### 7 · Reproduce")
    st.code(
        "python src/etl.py       # raw Home Credit CSVs -> application_features.parquet + data_quality.json (~24s)\n"
        "python src/train.py     # 5-fold LightGBM, isotonic calibration, SHAP, scorecard, simulator, figures (~2.5 min)\n"
        "streamlit run dashboard/app.py\n"
        "pytest -q               # invariant tests",
        language="bash",
    )
    st.caption("Source: Home Credit Default Risk (Kaggle: megancrenshaw/home-credit-default-risk, originally Home Credit Group / Kaggle). "
               "Raw data is not committed. Model file models/model_lgbm.txt is local-only; the dashboard reads committed CSV/JSON outputs.")
