"""Model training, calibration, scorecard, SHAP explainability and decision simulator.

Run after etl.py:
    python src/etl.py
    python src/train.py

Outputs (all CSV / JSON / PNG so they can be committed and served by the dashboard):
    outputs/metrics.json
    outputs/tables/{cv_folds,model_comparison,risk_bands,decision_curve,segment_default_rates,
                     feature_importance,shap_importance,holdout_pd,app_explain_sample}.csv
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
import matplotlib.ticker as mtick
import numpy as np
import pandas as pd
import shap
from sklearn.calibration import calibration_curve
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    average_precision_score,
    brier_score_loss,
    precision_recall_curve,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import StratifiedKFold, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from config import (
    BASE_ODDS,
    BASE_SCORE,
    DATA_PROCESSED,
    FIGURES,
    ID_COL,
    MODELS,
    N_FOLDS,
    OUTPUTS,
    PDO,
    RANDOM_STATE,
    RISK_BANDS,
    SHAP_GLOBAL_SAMPLE,
    TABLES,
    TARGET,
    TEST_SIZE,
)

warnings.filterwarnings("ignore")

# ---- Design system (shared with Projects 01–02) -------------------------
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

FACTOR = PDO / np.log(2)          # score points per doubling of odds
BAND_COLORS = [TEAL, "#3E9E9A", AMBER, "#E9834A", CORAL]


# =====================================================================
# 1. Feature preparation
# =====================================================================
def prepare_features(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.Series, list[str], list[str]]:
    y = df[TARGET].astype(int)
    drop = [TARGET, ID_COL]
    X = df.drop(columns=drop).copy()
    cat_cols = [c for c in X.columns if not pd.api.types.is_numeric_dtype(X[c])]
    for c in cat_cols:
        X[c] = X[c].astype("category")
    return X, y, cat_cols, list(X.columns)


# =====================================================================
# 2. Scorecard helpers
# =====================================================================
def pd_to_score(pd_: np.ndarray | float) -> np.ndarray | float:
    p = np.clip(np.asarray(pd_, dtype=float), 1e-6, 1 - 1e-6)
    odds = p / (1 - p)
    return BASE_SCORE - FACTOR * np.log(odds / (1.0 / BASE_ODDS))


def score_to_pd(score: np.ndarray | float) -> np.ndarray | float:
    log_odds = -(np.asarray(score, dtype=float) - BASE_SCORE) / FACTOR
    odds = (1.0 / BASE_ODDS) * np.exp(log_odds)
    return odds / (1 + odds)


def assign_band(pd_: pd.Series) -> pd.Series:
    out = pd.Series(index=pd_.index, dtype="object")
    for name, lo, hi in RISK_BANDS:
        out.loc[(pd_ >= lo) & (pd_ < hi)] = name
    return out


def ks_stat(y: np.ndarray, p: np.ndarray) -> float:
    fpr, tpr, _ = roc_curve(y, p)
    return float(np.max(tpr - fpr))


# =====================================================================
# 3. Models
# =====================================================================
LGBM_PARAMS = dict(
    n_estimators=2000,
    learning_rate=0.03,
    num_leaves=31,
    max_depth=-1,
    min_child_samples=50,
    subsample=0.8,
    subsample_freq=1,
    colsample_bytree=0.8,
    reg_alpha=0.1,
    reg_lambda=1.0,
    n_jobs=10,
    random_state=RANDOM_STATE,
    verbosity=-1,
)


def build_logreg(X_train: pd.DataFrame, y_train: pd.Series) -> Pipeline:
    num_cols = [c for c in X_train.columns if pd.api.types.is_numeric_dtype(X_train[c])]
    cat_cols = [c for c in X_train.columns if c not in num_cols]
    # Drop very-missing numeric columns for the linear baseline (keeps imputation clean)
    keep_num = [c for c in num_cols if X_train[c].isna().mean() <= 0.60]
    pre = ColumnTransformer([
        ("num", Pipeline([("impute", SimpleImputer(strategy="median")), ("scale", StandardScaler())]), keep_num),
        ("cat", Pipeline([
            ("impute", SimpleImputer(strategy="constant", fill_value="MISSING")),
            ("ohe", OneHotEncoder(handle_unknown="ignore", min_frequency=0.01, sparse_output=True)),
        ]), cat_cols),
    ])
    pipe = Pipeline([
        ("pre", pre),
        ("model", LogisticRegression(max_iter=2000, C=1.0, solver="lbfgs", random_state=RANDOM_STATE)),
    ])
    pipe.fit(X_train, y_train)
    return pipe


def cv_lightgbm(X_train, y_train, X_valid):
    skf = StratifiedKFold(n_splits=N_FOLDS, shuffle=True, random_state=RANDOM_STATE)
    oof = np.zeros(len(X_train))
    valid_preds = np.zeros(len(X_valid))
    folds = []
    best_iters = []
    for k, (tr, va) in enumerate(skf.split(X_train, y_train)):
        model = lgb.LGBMClassifier(**LGBM_PARAMS)
        model.fit(
            X_train.iloc[tr], y_train.iloc[tr],
            eval_set=[(X_train.iloc[va], y_train.iloc[va])],
            eval_metric="auc",
            callbacks=[lgb.early_stopping(100, verbose=False)],
        )
        oof[va] = model.predict_proba(X_train.iloc[va], num_iteration=model.best_iteration_)[:, 1]
        valid_preds += model.predict_proba(X_valid, num_iteration=model.best_iteration_)[:, 1] / N_FOLDS
        best_iters.append(int(model.best_iteration_))
        auc = roc_auc_score(y_train.iloc[va], oof[va])
        folds.append({"fold": k + 1, "train_rows": int(len(tr)), "valid_rows": int(len(va)),
                      "best_iteration": int(model.best_iteration_), "valid_auc": round(float(auc), 5)})
        print(f"  fold {k + 1}: AUC {auc:.5f} @ iter {model.best_iteration_}", flush=True)
    return oof, valid_preds, pd.DataFrame(folds), best_iters


def fit_final_model(X_train, y_train, n_estimators: int):
    model = lgb.LGBMClassifier(**{**LGBM_PARAMS, "n_estimators": n_estimators})
    model.fit(X_train, y_train)
    return model


# =====================================================================
# 4. Figures
# =====================================================================
def chart_segments(df: pd.DataFrame):
    d = df.copy()
    d["AGE_BAND"] = pd.cut(d["AGE_YEARS"], bins=[0, 26, 30, 35, 40, 45, 50, 55, 60, 100],
                           labels=["<26", "26–29", "30–34", "35–39", "40–44", "45–49", "50–54", "55–59", "60+"])
    d["INCOME_BAND"] = pd.qcut(d["AMT_INCOME_TOTAL"], 6, labels=["Lowest 1/6", "2", "3", "4", "5", "Highest 1/6"], duplicates="drop")
    base_rate = 100 * d[TARGET].mean()

    fig, axes = plt.subplots(1, 3, figsize=(13.2, 4.8))
    specs = [
        (d.groupby("AGE_BAND", observed=True)[TARGET].agg(["mean", "size"]), "Default rate by age band", "Age band (years)"),
        (d.groupby("INCOME_BAND", observed=True)[TARGET].agg(["mean", "size"]), "Default rate by income sextile", "Income sextile (6 = highest)"),
    ]
    for ax, (g, title, xl) in zip(axes[:2], specs):
        g["mean"] *= 100
        bars = ax.bar(range(len(g)), g["mean"], color=[TEAL if v < base_rate else CORAL for v in g["mean"]], width=0.68)
        for bar, (_, row) in zip(bars, g.iterrows()):
            ax.text(bar.get_x() + bar.get_width() / 2, row["mean"] + 0.25, f"{row['mean']:.1f}%", ha="center", fontsize=7.8, color=NAVY,
                    bbox=dict(facecolor="white", edgecolor="none", pad=0.3, alpha=0.85), zorder=6)
        ax.axhline(base_rate, color=SLATE, ls="--", lw=1.0, label=f"Avg {base_rate:.1f}%")
        ax.set_xticks(range(len(g)))
        ax.set_xticklabels([("Lowest" if s.startswith("Lowest") else "Highest" if s.startswith("Highest") else s) for s in g.index.astype(str)],
                           fontsize=7.2, rotation=30, ha="right")
        ax.set_title(title, loc="left")
        ax.set_xlabel(xl)
        ax.set_ylabel("Default rate (%)")
        ax.set_ylim(0, g["mean"].max() * 1.32)
        ax.grid(axis="y", color=GRID, lw=0.8)
        ax.set_axisbelow(True)
        ax.legend(frameon=False, fontsize=7.6, loc="upper right", handlelength=1.6)

    edu = d.groupby("NAME_EDUCATION_TYPE")[TARGET].agg(["mean", "size"]).sort_values("mean")
    edu["mean"] *= 100
    bars = axes[2].barh(edu.index, edu["mean"], color=[TEAL if v < base_rate else CORAL for v in edu["mean"]], height=0.62)
    for bar, (_, row) in zip(bars, edu.iterrows()):
        axes[2].text(bar.get_width() + 0.2, bar.get_y() + bar.get_height() / 2, f"{row['mean']:.1f}%  ({int(row['size']):,})",
                     va="center", fontsize=7.6, color=NAVY,
                     bbox=dict(facecolor="white", edgecolor="none", pad=0.6, alpha=0.85))
    axes[2].axvline(base_rate, color=SLATE, ls="--", lw=1.0)
    axes[2].set_xlim(0, edu["mean"].max() * 1.6)
    axes[2].set_title("Default rate by education", loc="left")
    axes[2].set_xlabel("Default rate (%)")
    axes[2].grid(axis="x", color=GRID, lw=0.8)
    axes[2].set_axisbelow(True)

    fig.suptitle("Default risk is concentrated in younger and less-educated applicants — income only helps at the top",
                 x=0.012, y=0.995, ha="left", fontsize=12.6, fontweight="bold", color=NAVY)
    fig.text(0.012, 0.905, "Home Credit application_train · 307,511 applications · 24,825 defaults (8.07%) · red = above the 8.1% average, teal = below",
             fontsize=9.0, color=SLATE)
    fig.tight_layout(rect=[0, 0, 1, 0.875])
    fig.savefig(FIGURES / "01_default_by_segment.png", bbox_inches="tight")
    plt.close(fig)


def chart_roc(y_test, p_lr, p_lgbm):
    fig, ax = plt.subplots(figsize=(6.8, 5.6))
    for p, name, color in [(p_lgbm, "LightGBM (gradient boosting)", TEAL), (p_lr, "Logistic regression baseline", AMBER)]:
        fpr, tpr, _ = roc_curve(y_test, p)
        auc = roc_auc_score(y_test, p)
        ax.plot(fpr, tpr, color=color, lw=2.4, label=f"{name} · AUC {auc:.4f} · KS {np.max(tpr - fpr):.3f}")
    ax.plot([0, 1], [0, 1], color=SLATE, ls=":", lw=1.0)
    ax.set_xlabel("False positive rate (good applicants flagged as risky)")
    ax.set_ylabel("True positive rate (defaults captured)")
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1.01)
    ax.grid(color=GRID, lw=0.8)
    ax.set_axisbelow(True)
    ax.legend(frameon=False, fontsize=8.8, loc="lower right")
    ax.set_title("The gradient-boosted model ranks risk far better than a linear scorecard", loc="left", pad=30)
    ax.text(0, 1.015, "ROC curves on the 20% holdout set (61,503 applications) · higher curve = better",
            transform=ax.transAxes, fontsize=9.0, color=SLATE)
    fig.tight_layout()
    fig.savefig(FIGURES / "02_roc_curves.png", bbox_inches="tight")
    plt.close(fig)


def chart_calibration(y_test, preds: dict[str, np.ndarray]):
    fig, ax = plt.subplots(figsize=(6.8, 5.2))
    ax.plot([0, 1], [0, 1], color=SLATE, ls=":", lw=1.0, label="Perfect calibration")
    styles = {
        "LightGBM (raw)": (AMBER, "--", "o"),
        "LightGBM (isotonic-calibrated)": (TEAL, "-", "o"),
        "Logistic regression": (CORAL, "-.", "s"),
    }
    for name, p in preds.items():
        frac_pos, mean_pred = calibration_curve(y_test, p, n_bins=12, strategy="quantile")
        color, ls, marker = styles[name]
        brier = brier_score_loss(y_test, p)
        ax.plot(mean_pred, frac_pos, color=color, ls=ls, marker=marker, ms=4.5, lw=2.0,
                label=f"{name} · Brier {brier:.4f}")
    ax.set_xlabel("Predicted probability of default (PD)")
    ax.set_ylabel("Actual default rate")
    ax.set_xlim(0, 0.42)
    ax.set_ylim(0, 0.42)
    ax.grid(color=GRID, lw=0.8)
    ax.set_axisbelow(True)
    ax.legend(frameon=False, fontsize=8.2, loc="upper left")
    ax.set_title("All three models are well calibrated — PD reads as a real default probability", loc="left", pad=30)
    ax.text(0, 1.015, "Reliability curves on the holdout set (12 quantile bins) · closer to the diagonal = predicted PD matches reality",
            transform=ax.transAxes, fontsize=9.0, color=SLATE)
    fig.tight_layout()
    fig.savefig(FIGURES / "03_calibration.png", bbox_inches="tight")
    plt.close(fig)


def chart_score_distribution(scores_good, scores_bad):
    fig, ax = plt.subplots(figsize=(8.8, 5.0))
    edge_scores = [float(pd_to_score(hi)) for _, _, hi in RISK_BANDS[:-1]]  # ~580, 558, 537, 512
    lo = float(max(430, np.percentile(np.concatenate([scores_good, scores_bad]), 0.5) - 10))
    hi = float(min(700, np.percentile(np.concatenate([scores_good, scores_bad]), 99.5) + 10))
    bins = np.arange(lo, hi + 4, 8)
    ax.hist(scores_good, bins=bins, density=True, color=AQUA, alpha=0.75, label="Good borrowers (repaid)")
    ax.hist(scores_bad, bins=bins, density=True, color=CORAL, alpha=0.7, label="Defaulters")
    for edge in edge_scores:
        ax.axvline(edge, color=NAVY, ls="--", lw=1.0, alpha=0.55)
    ax.set_ylim(0, ax.get_ylim()[1] * 1.22)
    # Band letter labels centred between the score cut-offs, above the histograms
    bounds = [lo] + edge_scores[::-1] + [hi]
    for i, (name, color) in enumerate(zip(["E", "D", "C", "B", "A"], BAND_COLORS[::-1])):
        mid = (bounds[i] + bounds[i + 1]) / 2
        ax.text(mid, ax.get_ylim()[1] * 0.90, name, ha="center", va="center", fontsize=13, color=color, fontweight="bold")
    ax.set_xlabel("Credit score (higher = safer)")
    ax.set_ylabel("Density")
    ax.set_xlim(lo, hi)
    ax.grid(axis="y", color=GRID, lw=0.8)
    ax.set_axisbelow(True)
    ax.legend(frameon=False, fontsize=8.8, loc="upper center", bbox_to_anchor=(0.5, -0.15), ncol=2)
    ax.set_title("Good borrowers sit well to the right of defaulters — the score separates them cleanly", loc="left", pad=28)
    ax.text(0, 1.02, "Score distribution on the holdout set · dashed lines = risk-band cut-offs (PD 4% / 8% / 15% / 30%) · A = safest, E = riskiest",
            transform=ax.transAxes, fontsize=8.8, color=SLATE)
    fig.tight_layout()
    fig.savefig(FIGURES / "04_score_distribution.png", bbox_inches="tight")
    plt.close(fig)


def chart_risk_bands(bands: pd.DataFrame):
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.2, 4.3))
    x = np.arange(len(bands))
    bars = ax1.bar(x, bands["share_of_applicants_pct"], color=BAND_COLORS, width=0.66)
    for bar, v in zip(bars, bands["share_of_applicants_pct"]):
        ax1.text(bar.get_x() + bar.get_width() / 2, v + 1.0, f"{v:.1f}%", ha="center", fontsize=8.8, color=NAVY, fontweight="bold")
    ax1.set_xticks(x)
    ax1.set_xticklabels([b.split(" ·")[0] for b in bands["risk_band"]])
    ax1.set_ylabel("Share of applicants (%)")
    ax1.set_ylim(0, bands["share_of_applicants_pct"].max() * 1.22)
    ax1.set_title("Where applicants land (holdout)", loc="left")
    ax1.grid(axis="y", color=GRID, lw=0.8)
    ax1.set_axisbelow(True)

    bars = ax2.bar(x, bands["actual_default_rate_pct"], color=BAND_COLORS, width=0.66)
    for bar, v, p in zip(bars, bands["actual_default_rate_pct"], bands["avg_predicted_pd_pct"]):
        ax2.text(bar.get_x() + bar.get_width() / 2, v + 1.0, f"{v:.1f}%\n(pred {p:.1f}%)", ha="center", fontsize=8.0, color=NAVY, fontweight="bold")
    ax2.set_xticks(x)
    ax2.set_xticklabels([b.split(" ·")[0] for b in bands["risk_band"]])
    ax2.set_ylabel("Actual default rate (%)")
    ax2.set_ylim(0, max(60, bands["actual_default_rate_pct"].max() * 1.22))
    ax2.yaxis.set_major_formatter(mtick.PercentFormatter())
    ax2.set_title("…and how often they actually default", loc="left")
    ax2.grid(axis="y", color=GRID, lw=0.8)
    ax2.set_axisbelow(True)

    de_share = bands.loc[bands["risk_band"].astype(str).str.startswith(("D", "E")), "share_of_applicants_pct"].sum()
    de_defaults = bands.loc[bands["risk_band"].astype(str).str.startswith(("D", "E")), "share_of_defaults_captured_pct"].sum()
    fig.suptitle(f"A five-band scorecard: the riskiest {de_share:.0f}% of applicants account for {de_defaults:.0f}% of all defaults",
                 x=0.012, ha="left", fontsize=12.8, fontweight="bold", color=NAVY)
    fig.text(0.012, 0.915, "Holdout predictions, isotonic-calibrated PD · bands: A <4% · B 4–8% · C 8–15% · D 15–30% · E >30%",
             fontsize=9.0, color=SLATE)
    fig.tight_layout(rect=[0, 0, 1, 0.89])
    fig.savefig(FIGURES / "05_risk_bands.png", bbox_inches="tight")
    plt.close(fig)


def chart_shap_global(shap_imp: pd.DataFrame):
    top = shap_imp.head(15).sort_values("mean_abs_shap")
    fig, ax = plt.subplots(figsize=(8.8, 6.0))
    colors = [CORAL if f in ("EXT_SOURCE_MEAN", "EXT_SOURCE_2", "EXT_SOURCE_3", "EXT_SOURCE_1") else TEAL for f in top["feature"]]
    bars = ax.barh(top["feature"], top["mean_abs_shap"], color=colors, height=0.66)
    for bar, v in zip(bars, top["mean_abs_shap"]):
        ax.text(bar.get_width() + top["mean_abs_shap"].max() * 0.012, bar.get_y() + bar.get_height() / 2,
                f"{v:.3f}", va="center", fontsize=8.2, color=NAVY)
    ax.set_xlim(0, top["mean_abs_shap"].max() * 1.15)
    ax.set_xlabel("Mean |SHAP value|  (average impact on the model's log-odds of default)")
    ax.set_title("What drives the model's decisions: external credit scores, then affordability and age", loc="left", pad=30)
    ax.text(0, 1.015, "TreeSHAP on 3,000 holdout applicants · log-odds scale · higher = more influence",
            transform=ax.transAxes, fontsize=9.0, color=SLATE)
    ax.grid(axis="x", color=GRID, lw=0.8)
    ax.set_axisbelow(True)
    fig.tight_layout()
    fig.savefig(FIGURES / "06_shap_global.png", bbox_inches="tight")
    plt.close(fig)


def chart_decision(dec: pd.DataFrame, approve_threshold: float):
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.6, 4.5))
    ax1.plot(dec["threshold"] * 100, dec["approval_rate_pct"], color=TEAL, lw=2.4, label="Approval rate")
    ax1.plot(dec["threshold"] * 100, dec["bad_rate_approved_pct"], color=CORAL, lw=2.4, label="Bad rate among approved")
    ax1.axvline(approve_threshold * 100, color=SLATE, ls="--", lw=1.0)
    ax1.text(approve_threshold * 100 + 0.9, 42, f"Default cut-off {approve_threshold*100:.0f}%", fontsize=8.6, color=SLATE,
             bbox=dict(facecolor="white", edgecolor="none", pad=0.8, alpha=0.9))
    ax1.set_xlabel("Approve if predicted PD ≤ threshold (%)")
    ax1.set_ylabel("Share of applicants (%)")
    ax1.set_ylim(0, 100)
    ax1.set_xlim(0, 60)
    ax1.yaxis.set_major_formatter(mtick.PercentFormatter())
    ax1.grid(color=GRID, lw=0.8)
    ax1.set_axisbelow(True)
    ax1.legend(frameon=False, fontsize=8.6, loc="center right")
    ax1.set_title("Approval vs risk trade-off", loc="left")

    ax2.plot(dec["threshold"] * 100, dec["expected_profit_per_1000"], color=TEAL, lw=2.6, label="Expected (calibrated PD)")
    ax2.plot(dec["threshold"] * 100, dec["realized_profit_per_1000"], color=AMBER, lw=2.0, ls="--", label="Realised (actual defaults)")
    ax2.axvline(approve_threshold * 100, color=SLATE, ls="--", lw=1.0)
    ax2.axhline(0, color=SLATE, lw=1.0)
    best_row = dec.loc[dec["expected_profit_per_1000"].idxmax()]
    ax2.scatter([best_row["threshold"] * 100], [best_row["expected_profit_per_1000"]], color=CORAL, zorder=5, s=40)
    ax2.annotate(f"Peak at {best_row['threshold']*100:.0f}% PD (break-even)\n{best_row['approval_rate_pct']:.0f}% approved",
                 xy=(best_row["threshold"] * 100, best_row["expected_profit_per_1000"]),
                 xytext=(best_row["threshold"] * 100 + 6, best_row["expected_profit_per_1000"] * 0.80),
                 fontsize=8.4, color=NAVY, arrowprops=dict(arrowstyle="->", color=NAVY, lw=0.8))
    ax2.set_xlabel("Approve if predicted PD ≤ threshold (%)")
    ax2.set_ylabel("Profit per 1,000 applications (× avg loan principal)")
    ax2.set_xlim(0, 60)
    ax2.set_ylim(0, best_row["expected_profit_per_1000"] * 1.18)
    ax2.grid(color=GRID, lw=0.8)
    ax2.set_axisbelow(True)
    ax2.legend(frameon=False, fontsize=8.2, loc="lower left")
    ax2.set_title("Portfolio profit peaks at the break-even PD", loc="left")

    fig.suptitle("Decision simulator: a 12% margin and 60% loss-given-default imply break-even at a 16.7% default probability",
                 x=0.012, ha="left", fontsize=12.4, fontweight="bold", color=NAVY)
    fig.text(0.012, 0.91, "Holdout set (61,503 applications) · profit = (1 − PD) × margin − PD × LGD per approved loan; portfolio = approval rate × per-loan profit × 1,000",
             fontsize=8.8, color=SLATE)
    fig.tight_layout(rect=[0, 0, 1, 0.885])
    fig.savefig(FIGURES / "07_decision_curve.png", bbox_inches="tight")
    plt.close(fig)


def _seg_record(seg: pd.DataFrame, dimension: str, ascending: bool) -> dict:
    r = seg.loc[seg["dimension"] == dimension].sort_values("default_rate_pct", ascending=ascending).iloc[0]
    return {
        "segment_value": str(r["segment_value"]),
        "applicants": int(r["applicants"]),
        "default_rate_pct": float(r["default_rate_pct"]),
    }


# =====================================================================
# 5. Main
# =====================================================================
def main():
    t0 = time.time()
    FIGURES.mkdir(parents=True, exist_ok=True)
    TABLES.mkdir(parents=True, exist_ok=True)
    MODELS.mkdir(parents=True, exist_ok=True)

    quality = json.loads((DATA_PROCESSED / "data_quality.json").read_text())
    df = pd.read_parquet(DATA_PROCESSED / "application_features.parquet")
    print(f"Loaded {df.shape[0]:,} × {df.shape[1]:,}", flush=True)

    X, y, cat_cols, feature_cols = prepare_features(df)
    X_train, X_valid, y_train, y_valid = train_test_split(
        X, y, test_size=TEST_SIZE, stratify=y, random_state=RANDOM_STATE,
    )
    print(f"Train {len(X_train):,} (default {100*y_train.mean():.2f}%) · Holdout {len(X_valid):,} (default {100*y_valid.mean():.2f}%)", flush=True)

    # ---- Logistic regression baseline -------------------------------------
    print("Training logistic regression baseline ...", flush=True)
    lr = build_logreg(X_train, y_train)
    p_lr = lr.predict_proba(X_valid)[:, 1]

    # ---- LightGBM 5-fold CV on train --------------------------------------
    print("Training LightGBM (5-fold CV) ...", flush=True)
    oof, p_lgbm_raw_valid, folds_df, best_iters = cv_lightgbm(X_train, y_train, X_valid)
    folds_df["oof_auc_full"] = round(float(roc_auc_score(y_train, oof)), 5)
    folds_df.to_csv(TABLES / "cv_folds.csv", index=False)

    # ---- Calibration (isotonic on OOF) ------------------------------------
    iso = IsotonicRegression(out_of_bounds="clip", y_min=1e-5, y_max=1 - 1e-5)
    iso.fit(oof, y_train.values)
    p_cal_valid = iso.predict(p_lgbm_raw_valid)
    # Calibration quality on holdout (raw vs calibrated)
    ece_raw = float(np.mean(np.abs(calibration_curve(y_valid, p_lgbm_raw_valid, n_bins=15, strategy="quantile")[0]
                                 - calibration_curve(y_valid, p_lgbm_raw_valid, n_bins=15, strategy="quantile")[1])))
    ece_cal = float(np.mean(np.abs(calibration_curve(y_valid, p_cal_valid, n_bins=15, strategy="quantile")[0]
                                 - calibration_curve(y_valid, p_cal_valid, n_bins=15, strategy="quantile")[1])))
    brier_raw = brier_score_loss(y_valid, p_lgbm_raw_valid)
    brier_cal = brier_score_loss(y_valid, p_cal_valid)

    # ---- Final model (production artifact) --------------------------------
    n_final = int(round(np.mean(best_iters) * 1.1))
    print(f"Fitting final LightGBM on full train ({n_final} trees) ...", flush=True)
    final_model = fit_final_model(X_train, y_train, n_final)
    final_model.booster_.save_model(str(MODELS / "model_lgbm.txt"))

    # ---- Model comparison --------------------------------------------------
    def row(name, p, cv_auc=None, cv_std=None):
        return {
            "model": name,
            "holdout_auc": round(float(roc_auc_score(y_valid, p)), 5),
            "holdout_pr_auc": round(float(average_precision_score(y_valid, p)), 5),
            "holdout_ks": round(ks_stat(y_valid.values, p), 4),
            "holdout_brier": round(float(brier_score_loss(y_valid, p)), 5),
            "cv_auc_mean": round(float(cv_auc), 5) if cv_auc is not None else np.nan,
            "cv_auc_std": round(float(cv_std), 5) if cv_std is not None else np.nan,
        }

    comp = pd.DataFrame([
        row("Logistic regression baseline", p_lr),
        row("LightGBM (raw)", p_lgbm_raw_valid, folds_df["valid_auc"].mean(), folds_df["valid_auc"].std(ddof=0)),
        row("LightGBM (isotonic-calibrated)", p_cal_valid, folds_df["valid_auc"].mean(), folds_df["valid_auc"].std(ddof=0)),
    ])
    comp.to_csv(TABLES / "model_comparison.csv", index=False)
    print(comp.to_string(index=False), flush=True)

    # ---- Score, bands, holdout table --------------------------------------
    score = pd_to_score(p_cal_valid)
    holdout = pd.DataFrame({
        ID_COL: df.loc[X_valid.index, ID_COL].values,
        "TARGET": y_valid.values,
        "pd_calibrated": np.round(p_cal_valid, 6),
        "pd_raw": np.round(p_lgbm_raw_valid, 6),
        "score": np.round(score, 1),
    })
    holdout["risk_band"] = assign_band(holdout["pd_calibrated"])
    holdout["decision_12pct"] = np.where(holdout["pd_calibrated"] <= 0.12, "Approve", "Decline")
    holdout.to_csv(TABLES / "holdout_pd.csv", index=False)

    bands = (
        holdout.groupby("risk_band", observed=True)
        .agg(
            applicants=("TARGET", "size"),
            defaults=("TARGET", "sum"),
            actual_default_rate_pct=("TARGET", lambda s: round(100 * s.mean(), 2)),
            avg_predicted_pd_pct=("pd_calibrated", lambda s: round(100 * s.mean(), 2)),
            avg_score=("score", "mean"),
            approved_share_pct=("decision_12pct", lambda s: round(100 * s.eq("Approve").mean(), 1)),
        )
        .reset_index()
    )
    bands["share_of_applicants_pct"] = (100 * bands["applicants"] / len(holdout)).round(2)
    bands["share_of_defaults_captured_pct"] = (100 * bands["defaults"] / holdout["TARGET"].sum()).round(2)
    order = [b[0] for b in RISK_BANDS]
    bands["risk_band"] = pd.Categorical(bands["risk_band"], categories=order, ordered=True)
    bands = bands.sort_values("risk_band").reset_index(drop=True)
    bands.to_csv(TABLES / "risk_bands.csv", index=False)
    print(bands.to_string(index=False), flush=True)

    # ---- Segment default rates --------------------------------------------
    seg = df.loc[X_valid.index, [TARGET, "AGE_YEARS", "AMT_INCOME_TOTAL", "NAME_EDUCATION_TYPE",
                                 "NAME_CONTRACT_TYPE", "CODE_GENDER", "EXT_SOURCE_MEAN"]].copy()
    seg["AGE_BAND"] = pd.cut(seg["AGE_YEARS"], bins=[0, 26, 30, 35, 40, 45, 50, 55, 60, 100],
                             labels=["<26", "26-29", "30-34", "35-39", "40-44", "45-49", "50-54", "55-59", "60+"])
    seg["INCOME_BAND"] = pd.qcut(seg["AMT_INCOME_TOTAL"], 6, labels=["Q1 lowest", "Q2", "Q3", "Q4", "Q5", "Q6 highest"], duplicates="drop")
    seg["EXT_SOURCE_BAND"] = pd.qcut(seg["EXT_SOURCE_MEAN"], 5, labels=["Lowest 20%", "20-40%", "40-60%", "60-80%", "Highest 20%"], duplicates="drop")
    rows = []
    for dim in ["AGE_BAND", "INCOME_BAND", "NAME_EDUCATION_TYPE", "NAME_CONTRACT_TYPE", "CODE_GENDER", "EXT_SOURCE_BAND"]:
        g = seg.groupby(dim, observed=True)[TARGET].agg(["mean", "size"]).reset_index()
        g.columns = ["segment_value", "default_rate", "applicants"]
        g.insert(0, "dimension", dim.replace("NAME_", "").replace("_TYPE", ""))
        g["default_rate_pct"] = (100 * g["default_rate"]).round(2)
        rows.append(g[["dimension", "segment_value", "applicants", "default_rate_pct"]])
    seg_out = pd.concat(rows, ignore_index=True)
    seg_out["segment_value"] = seg_out["segment_value"].astype(str)
    seg_out.to_csv(TABLES / "segment_default_rates.csv", index=False)

    # ---- Feature importance & SHAP ----------------------------------------
    print("Computing SHAP explanations ...", flush=True)
    gain_imp = pd.DataFrame({
        "feature": feature_cols,
        "gain": final_model.booster_.feature_importance(importance_type="gain"),
        "splits": final_model.booster_.feature_importance(importance_type="split"),
    }).sort_values("gain", ascending=False)
    gain_imp["gain_share_pct"] = (100 * gain_imp["gain"] / gain_imp["gain"].sum()).round(2)
    gain_imp.to_csv(TABLES / "feature_importance.csv", index=False)

    # Pick the explainability sample stratified on TARGET so both classes are visible
    rng = np.random.RandomState(RANDOM_STATE)
    n_sample = min(SHAP_GLOBAL_SAMPLE, len(X_valid))
    idx_pos = rng.choice(np.where(y_valid == 1)[0], size=int(n_sample * y_valid.mean()), replace=False)
    idx_neg = rng.choice(np.where(y_valid == 0)[0], size=n_sample - len(idx_pos), replace=False)
    sample_idx = np.sort(np.concatenate([idx_pos, idx_neg]))
    X_sample = X_valid.iloc[sample_idx].reset_index(drop=True)
    y_sample = y_valid.iloc[sample_idx].reset_index(drop=True)
    p_sample = p_cal_valid[sample_idx]

    explainer = shap.TreeExplainer(final_model)
    sv = explainer.shap_values(X_sample, check_additivity=False)
    if isinstance(sv, list):
        sv = sv[1] if len(sv) > 1 else sv[0]
    sv = np.asarray(sv)
    if sv.ndim == 3:
        sv = sv[:, :, 1]
    ev = explainer.expected_value
    if isinstance(ev, (list, np.ndarray)):
        ev = float(np.ravel(ev)[-1])
    else:
        ev = float(ev)

    shap_imp = pd.DataFrame({
        "feature": feature_cols,
        "mean_abs_shap": np.abs(sv).mean(axis=0),
    }).sort_values("mean_abs_shap", ascending=False).reset_index(drop=True)
    shap_imp["share_pct"] = (100 * shap_imp["mean_abs_shap"] / shap_imp["mean_abs_shap"].sum()).round(2)
    shap_imp.to_csv(TABLES / "shap_importance.csv", index=False)

    # Per-applicant explanation table for the dashboard (top 12 features)
    top_feats = shap_imp["feature"].head(12).tolist()
    top_col_idx = [feature_cols.index(f) for f in top_feats]
    exp = pd.DataFrame({
        ID_COL: df.loc[X_valid.index, ID_COL].values[sample_idx],
        "TARGET": y_sample.values,
        "pd_calibrated": np.round(p_sample, 6),
        "score": np.round(pd_to_score(p_sample), 1),
        "risk_band": assign_band(pd.Series(p_sample)).values,
    })
    for f, j in zip(top_feats, top_col_idx):
        vals = X_sample[f]
        if isinstance(vals.dtype, pd.CategoricalDtype):
            exp[f"fv_{f}"] = vals.astype(str).values
        else:
            exp[f"fv_{f}"] = np.round(vals.astype(float).values, 3)
        exp[f"sv_{f}"] = np.round(sv[:, j], 4)
    exp.to_csv(TABLES / "app_explain_sample.csv", index=False)
    (OUTPUTS / "shap_meta.json").write_text(json.dumps({
        "top_features": top_feats,
        "base_value_logodds": round(ev, 4),
        "base_pd": round(float(1 / (1 + np.exp(-ev))), 4),
        "n_rows": int(len(exp)),
        "sample_stratified_note": "Stratified sample of holdout applicants (default rate preserved).",
    }, indent=2))

    # ---- Decision simulator ------------------------------------------------
    lo, hi = 0.02, 0.60
    thresholds = np.round(np.arange(lo, hi + 1e-9, 0.01), 2)
    margin, lgd = 0.12, 0.60
    y_h = holdout["TARGET"].values
    pd_h = holdout["pd_calibrated"].values
    n_h = len(holdout)
    dec_rows = []
    for t in thresholds:
        appr = pd_h <= t
        if appr.sum() == 0:
            continue
        n_appr = int(appr.sum())
        approval_rate = n_appr / n_h
        exp_profit_loan = ((1 - pd_h[appr]) * margin - pd_h[appr] * lgd).mean()   # fraction of principal per approved loan
        real_profit_loan = ((1 - y_h[appr]) * margin - y_h[appr] * lgd).mean()
        dec_rows.append({
            "threshold": float(t),
            "approved": n_appr,
            "approval_rate_pct": round(100 * approval_rate, 2),
            "bad_rate_approved_pct": round(100 * y_h[appr].mean(), 2),
            "defaults_captured_pct": round(100 * y_h[appr].sum() / y_h.sum(), 2),
            "expected_profit_per_loan_pct": round(100 * exp_profit_loan, 3),
            "realized_profit_per_loan_pct": round(100 * real_profit_loan, 3),
            "expected_profit_per_1000": round(1000 * approval_rate * exp_profit_loan, 2),
            "realized_profit_per_1000": round(1000 * approval_rate * real_profit_loan, 2),
        })
    dec = pd.DataFrame(dec_rows)
    dec.to_csv(TABLES / "decision_curve.csv", index=False)
    row_12 = dec.loc[np.isclose(dec["threshold"], 0.12)].iloc[0]
    best_row = dec.loc[dec["expected_profit_per_1000"].idxmax()]
    row_5 = dec.loc[np.isclose(dec["threshold"], 0.05)].iloc[0] if np.isclose(dec["threshold"], 0.05).any() else dec.iloc[0]

    # ---- Figures ------------------------------------------------------------
    print("Drawing figures ...", flush=True)
    chart_segments(df)
    chart_roc(y_valid, p_lr, p_lgbm_raw_valid)
    chart_calibration(y_valid, {
        "LightGBM (raw)": p_lgbm_raw_valid,
        "LightGBM (isotonic-calibrated)": p_cal_valid,
        "Logistic regression": p_lr,
    })
    chart_score_distribution(score[y_valid.values == 0], score[y_valid.values == 1])
    chart_risk_bands(bands)
    chart_shap_global(shap_imp)
    chart_decision(dec, 0.12)

    # ---- Metrics JSON -------------------------------------------------------
    lgb_row = comp.loc[comp["model"] == "LightGBM (raw)"].iloc[0]
    cal_row = comp.loc[comp["model"] == "LightGBM (isotonic-calibrated)"].iloc[0]
    lr_row = comp.loc[comp["model"] == "Logistic regression baseline"].iloc[0]
    band_e = bands.loc[bands["risk_band"].astype(str).str.startswith("E")].iloc[0]
    band_a = bands.loc[bands["risk_band"].astype(str).str.startswith("A")].iloc[0]
    band_d = bands.loc[bands["risk_band"].astype(str).str.startswith("D")].iloc[0]
    band_c = bands.loc[bands["risk_band"].astype(str).str.startswith("C")].iloc[0]
    high_risk_bands = bands.loc[bands["risk_band"].astype(str).str.startswith(("D", "E"))]
    low_risk_bands = bands.loc[bands["risk_band"].astype(str).str.startswith(("A", "B"))]

    metrics = {
        "dataset": {
            "name": "Home Credit Default Risk — application_train",
            "applications": int(len(df)),
            "features": int(len(feature_cols)),
            "defaults": int(y.sum()),
            "default_rate_pct": round(float(100 * y.mean()), 2),
            "train_rows": int(len(X_train)),
            "holdout_rows": int(len(X_valid)),
            "train_default_rate_pct": round(float(100 * y_train.mean()), 2),
            "holdout_default_rate_pct": round(float(100 * y_valid.mean()), 2),
        },
        "data_quality": quality,
        "models": {
            "logreg": {k: (float(lr_row[k]) if pd.notna(lr_row[k]) else None) for k in ["holdout_auc", "holdout_pr_auc", "holdout_ks", "holdout_brier"]},
            "lgbm_raw": {k: (float(lgb_row[k]) if pd.notna(lgb_row[k]) else None) for k in ["holdout_auc", "holdout_pr_auc", "holdout_ks", "holdout_brier"]},
            "lgbm_calibrated": {k: (float(cal_row[k]) if pd.notna(cal_row[k]) else None) for k in ["holdout_auc", "holdout_pr_auc", "holdout_ks", "holdout_brier"]},
            "cv_auc_mean": round(float(folds_df["valid_auc"].mean()), 5),
            "cv_auc_std": round(float(folds_df["valid_auc"].std(ddof=0)), 5),
            "cv_folds": int(len(folds_df)),
            "final_n_estimators": n_final,
            "auc_lift_vs_logreg": round(float(lgb_row["holdout_auc"] - lr_row["holdout_auc"]), 5),
            "pr_auc_lift_vs_baseline_rate": round(float(lgb_row["holdout_pr_auc"] - y_valid.mean()), 5),
        },
        "calibration": {
            "brier_raw": round(float(brier_raw), 5),
            "brier_calibrated": round(float(brier_cal), 5),
            "mean_abs_calibration_error_raw_pct": round(100 * ece_raw, 2),
            "mean_abs_calibration_error_calibrated_pct": round(100 * ece_cal, 2),
            "mean_predicted_pd_calibrated_pct": round(float(100 * p_cal_valid.mean()), 2),
            "actual_default_rate_holdout_pct": round(float(100 * y_valid.mean()), 2),
            "calibrator": "Isotonic regression fitted on 5-fold out-of-fold predictions (train only)",
        },
        "scorecard": {
            "base_score": BASE_SCORE,
            "base_odds_good_to_bad": BASE_ODDS,
            "pdo": PDO,
            "score_formula": "score = BASE_SCORE - (PDO / ln 2) * ln( odds_bad / (1 / BASE_ODDS) )",
            "score_mean_holdout": round(float(score.mean()), 1),
            "score_median_holdout": round(float(np.median(score)), 1),
            "score_cutoff_at_12pct_pd": round(float(pd_to_score(0.12)), 1),
            "score_cutoff_at_30pct_pd": round(float(pd_to_score(0.30)), 1),
            "bands": [
                {
                    "band": str(r["risk_band"]),
                    "applicants": int(r["applicants"]),
                    "share_pct": float(r["share_of_applicants_pct"]),
                    "share_of_defaults_captured_pct": float(r["share_of_defaults_captured_pct"]),
                    "actual_default_rate_pct": float(r["actual_default_rate_pct"]),
                    "avg_predicted_pd_pct": float(r["avg_predicted_pd_pct"]),
                    "avg_score": round(float(r["avg_score"]), 1),
                    "approved_share_pct": float(r["approved_share_pct"]),
                }
                for _, r in bands.iterrows()
            ],
        },
        "decision_defaults": {
            "margin": margin,
            "lgd": lgd,
            "approve_threshold": 0.12,
            "breakeven_pd_pct": round(100 * margin / (margin + lgd), 2),
            "at_12pct": row_12.to_dict(),
            "at_5pct": row_5.to_dict(),
            "profit_maximising_threshold": float(best_row["threshold"]),
            "profit_maximising_approval_rate_pct": float(best_row["approval_rate_pct"]),
            "profit_maximising_bad_rate_pct": float(best_row["bad_rate_approved_pct"]),
            "profit_maximising_expected_profit_per_1000": float(best_row["expected_profit_per_1000"]),
            "profit_maximising_realized_profit_per_1000": float(best_row["realized_profit_per_1000"]),
        },
        "shap": {
            "base_value_logodds": round(ev, 4),
            "base_pd_pct": round(float(100 / (1 + np.exp(-ev))), 2),
            "sample_rows": int(len(exp)),
            "top_features": [
                {"feature": r["feature"], "mean_abs_shap": round(float(r["mean_abs_shap"]), 4),
                 "share_pct": float(r["share_pct"])}
                for _, r in shap_imp.head(12).iterrows()
            ],
        },
        "segments": {
            "highest_default_age_band": _seg_record(seg_out, "AGE_BAND", False),
            "lowest_default_age_band": _seg_record(seg_out, "AGE_BAND", True),
            "highest_default_education": _seg_record(seg_out, "EDUCATION", False),
            "lowest_default_education": _seg_record(seg_out, "EDUCATION", True),
        },
    }
    with open(OUTPUTS / "metrics.json", "w") as f:
        json.dump(metrics, f, indent=2)

    print(f"\nDone in {time.time() - t0:.1f}s")
    print(json.dumps(metrics["models"], indent=2))
    print(json.dumps(metrics["calibration"], indent=2))
    print(json.dumps(metrics["decision_defaults"]["at_12pct"], indent=2))
    print(json.dumps(metrics["shap"]["top_features"][:5], indent=2))


if __name__ == "__main__":
    main()
