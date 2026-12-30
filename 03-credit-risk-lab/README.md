# 03 · Credit Default Risk — Explainable Scorecard & Decision Simulator

**Role target:** Data Scientist (portfolio project 3 of 4)
**Stack:** Python (pandas, NumPy, scikit-learn), LightGBM, SHAP, Matplotlib/Plotly, Streamlit
**Dataset:** [Home Credit Default Risk](https://www.kaggle.com/datasets/megancrenshaw/home-credit-default-risk) — 307,511 loan applications, 8.07% default, with prior credit-bureau and previous-application history.
**Live app:** Streamlit Community Cloud (link added after deployment)

---

## The business problem

A lender needs to decide **who to approve, at what price, and why**. A credit scorecard has to do three things at once:

1. **Rank** risk — separate likely defaulters from good borrowers (AUC, KS, PR-AUC).
2. **Quantify** risk — output a probability of default (PD) and a score that a credit officer can act on (calibration, score bands).
3. **Explain** risk — tell the applicant and the regulator which factors drove the decision (SHAP, scorecard bands), and turn PD into a money decision (expected profit per approved loan).

This project builds the full chain: ETL and feature engineering → baseline logistic scorecard → LightGBM → out-of-fold isotonic calibration → points scorecard with A–E risk bands → SHAP explanations → decision simulator → 6-page Streamlit dashboard.

## What I built

| Layer | What it does | Output |
|---|---|---|
| **ETL (Python)** | Joins `application_train` (307,511 × 122) with aggregated `bureau` (1,716,428 rows → 20 features) and `previous_application` (1,670,214 rows → 17 features); cleans sentinels (`DAYS_EMPLOYED = 365,243`) and `XNA` codes; builds 12 affordability/stability/credit ratios | `application_features.parquet` (307,511 × 173 = **171 features**), `data_quality.json` |
| **Baseline scorecard** | Median imputation + standardisation + one-hot → logistic regression | Holdout AUC **0.7631**, KS 0.392 |
| **Gradient boosting** | LightGBM, 5-fold stratified CV with early stopping in every fold, final model on 100% of train | 5-fold CV AUC **0.7766 ± 0.0012**; holdout AUC **0.7815 raw / 0.7812 calibrated**; KS **0.420**; PR-AUC **0.272** (vs 0.081 base rate) |
| **Calibration** | Isotonic regression fitted on out-of-fold training predictions only → calibrated PD | Mean predicted PD **8.08%** vs actual **8.07%**; calibration error **0.38%**; Brier **0.0661** |
| **Points scorecard** | `score = 600 − (20/ln2) × ln(odds_bad / (1/50))`; 20 points per doubling of odds; A–E bands by PD | 12% PD → score **545**; 30% PD → score **512**; 5-band table with actual vs predicted default |
| **Explainability** | TreeSHAP on 3,000 stratified holdout applicants — global importance + per-applicant contributions | **EXT_SOURCE_MEAN = 15.3%** of total SHAP magnitude; top 12 drivers stored for the interactive explorer |
| **Decision simulator** | Profit = `(1 − PD) × margin − PD × LGD`; break-even PD = margin / (margin + LGD); expected vs realised profit, approval rate, bad rate by threshold | At 12% cut-off: **79.5%** approved, **4.43%** bad rate, **69.3×** principal per 1,000 applications; profit peaks at the **16.7%** break-even PD (**70.7×**) |
| **Dashboard** | 6 pages: Overview, Model Performance, Risk Bands & Scorecard, Explainability (SHAP), Decision Simulator, Methodology | `dashboard/app.py` |

## Headline findings

- **Ranking works.** LightGBM holdout AUC **0.781** vs logistic baseline **0.763** (+1.8 pp), KS **0.421** vs 0.392, PR-AUC **0.272** vs 0.252. With an 8.07% default rate, PR-AUC is **3.4× the base rate**. 5-fold CV (0.7766 ± 0.0012) confirms the result is not a lucky split.
- **Probabilities are real.** After out-of-fold isotonic calibration, mean predicted PD is **8.08%** vs the actual **8.07%**, and mean calibration error is **0.38%**. Band A predicts **2.1%** and delivers **2.1%**; band E predicts **40.3%** and delivers **41.7%**. That is what lets a PD be used as money.
- **The scorecard concentrates risk.** Bands D + E are **15.4%** of applicants but **48.1%** of all defaults (21.0% and 41.7% actual default rates). Bands A + B are **66.7%** of applicants and only **28.2%** of defaults (2.1% and 5.7%).
- **What drives the model.** External credit score (mean of the three EXT_SOURCE scores) carries **15.3%** of total SHAP magnitude; then loan term (3.6%), gender (3.2%), employer/organisation type (3.1%), bureau debt-to-credit (2.8%) and previous loan term (2.8%). It behaves like a credit analyst: external scores first, then affordability, stability and prior bureau behaviour.
- **Decisions change.** With a 12% margin and 60% LGD, break-even PD is **16.7%**. A 12% approval cut-off approves **79.5%** of applicants with a **4.43%** bad rate, capturing 43.6% of all defaults, at **69.3× average loan principal per 1,000 applications**. The profit-maximising cut-off is the break-even 16.7% PD (**86.9%** approved, **5.22%** bad rate, **70.7×**) — and the curve is **flat** between 8% and 16% (69.3 vs 70.7), which turns the choice into a risk-appetite conversation rather than a maths one.
- **Honest calibration note.** LightGBM with log-loss was already well calibrated raw (Brier 0.06612 vs 0.06614 calibrated). Isotonic calibration improves the tail and enforces a monotonic PD mapping, at the cost of a tiny AUC drop (0.78146 → 0.78123) from ties. Both models are reported.
- **Default is not random.** On the full data: age <26 defaults at **11.7%** vs 60+ at **4.9%**; lower-secondary education **10.9%** vs higher education **5.4%**; lowest external-score quintile **18.9%** vs highest **2.5%**. Income only matters at the top (highest sextile 6.5% vs 8.1–8.7% elsewhere).

## The scorecard (points formula)

```
score = 600 − (20 / ln 2) × ln( odds_bad / (1/50) )
```

- At a 2% default probability (50:1 good:bad odds) the score is **600**; every **20 points** doubles the odds of default. Higher = safer.
- **Bands (calibrated PD):** A <4% · B 4–8% · C 8–15% · D 15–30% · E >30% → score cut-offs **579 / 558 / 537 / 512**; the 12% approval cut-off is **545**.

| Band | Applicants | Share | Actual default | Avg predicted PD | Avg score | Approved at 12% |
|---|---:|---:|---:|---:|---:|---:|
| A · Very low | 25,795 | 41.9% | 2.1% | 2.1% | 601 | 100% |
| B · Low | 15,196 | 24.7% | 5.7% | 5.8% | 568 | 100% |
| C · Moderate | 11,061 | 18.0% | 10.6% | 11.0% | 548 | 71.4% |
| D · Elevated | 7,497 | 12.2% | 21.0% | 20.5% | 527 | 0% |
| E · High | 1,954 | 3.2% | 41.7% | 40.3% | 499 | 0% |

## Key files

```
03-credit-risk-lab/
├── src/
│   ├── config.py          # paths, scorecard constants, risk bands, simulator defaults
│   ├── etl.py             # joins application + bureau + previous_application → features + quality audit
│   └── train.py           # LogReg baseline, 5-fold LightGBM, isotonic calibration, scorecard,
│                          # SHAP, decision curve, 7 figures, metrics.json
├── dashboard/app.py       # 6-page Streamlit app (incl. live decision simulator + SHAP explorer)
├── outputs/
│   ├── metrics.json
│   ├── shap_meta.json
│   ├── executive_summary.md
│   ├── figures/           # 7 PNGs
│   └── tables/            # 9 CSVs (holdout_pd, risk_bands, decision_curve, SHAP sample, …)
├── docs/                  # teach pack, interview Q&A, demo script, quiz
├── tests/                 # invariant tests
├── requirements.txt
└── README.md
```

## How to run

```bash
cd 03-credit-risk-lab
python -m pip install -r requirements.txt

# Data (not committed): download the Kaggle dataset into data/raw/
#   application_train.csv, bureau.csv, previous_application.csv  (+ HomeCredit_columns_description.csv)
#   python -c "import kagglehub; print(kagglehub.dataset_download('megancrenshaw/home-credit-default-risk'))"

python src/etl.py        # ~24s  → application_features.parquet + data_quality.json
python src/train.py      # ~2.5 min → tables, figures, metrics.json, models/model_lgbm.txt
streamlit run dashboard/app.py
pytest -q                # invariant tests
```

`models/model_lgbm.txt` is **not committed** (retrain to reproduce); the dashboard reads only committed CSV/JSON outputs, so it runs without the model file. Raw data is excluded by the root `.gitignore`.

## Limitations (say these before an interviewer asks)

- **No cost data or currency.** Home Credit is anonymised; profit is expressed as a share of loan principal (or multiples of the average loan principal per 1,000 applications). Margin and LGD are assumptions.
- **Only three of the seven tables are used.** `bureau_balance`, `installments_payments`, `POS_CASH_balance` and `credit_card_balance` are excluded to keep the pipeline reproducible in minutes; a stronger model uses them (public leaderboard AUC ~0.78–0.80).
- **Observational, not a policy experiment.** We estimate default risk and simulate a decision rule; we did not estimate the causal effect of approving or declining.
- **Fairness is not audited here.** Gender and education carry signal; a production model needs disparate-impact testing, protected-attribute removal or retraining, and monitoring.
- **Historic data (Home Credit, 2016–2018).** The method is general; the numbers are not current benchmarks.
- **Calibration is population-specific.** Isotonic regression is fitted on this population; drift or a new product mix requires recalibration.
- **AUC treats all errors equally.** The asymmetric costs of false positives and false negatives enter only through the decision simulator and actions — not the ranking metric.

## Source

Home Credit Default Risk dataset (Kaggle, `megancrenshaw/home-credit-default-risk` mirror of the Home Credit Group competition data). Raw files are not committed.
