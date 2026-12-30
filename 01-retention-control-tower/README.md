# 01 · Revenue-at-Risk & Customer Retention Control Tower

**Role target:** Data Analyst (portfolio project 1 of 4)
**Stack:** Python (pandas, NumPy), DuckDB SQL, Matplotlib, Streamlit, Plotly
**Dataset:** [UCI Online Retail II](https://doi.org/10.24432/C5CG6D) — 1,067,371 transactions from a UK online giftware retailer, Dec 2009 – Dec 2011.
**Live app:** Streamlit Community Cloud (link added after deployment)

---

## The business problem

A wholesale giftware retailer has 5,878 identified customers but no structured view of **who is slipping away and how much revenue sits behind them**. Leadership needs three answers:

1. **Where is revenue concentrated?** Which customers actually matter?
2. **Who is at risk right now?** How much trailing-12-month revenue is exposed?
3. **Who should the retention team call first?** A ranked, exportable action list.

## What I built

| Layer | What it does | Output |
|---|---|---|
| **ETL (Python)** | Cleans 2 Excel sheets: dedupes, removes cancellations, non-positive qty/price, separates guest rows | 1,007,910 valid lines · £20.46M · 39.1s |
| **SQL (DuckDB)** | Monthly KPIs, Pareto curve, country summary | 3 CSV tables |
| **Features (Python)** | Point-in-time snapshot: recency, frequency, monetary, 90-day momentum | 4,264 active customers scored |
| **RFM + segments** | Rank-based quintiles 1–5, 9 business-readable segments | 9 segments |
| **Risk score** | Transparent 0–85 score: recency (max 50) + 90-day revenue decline (max 35) | High / Medium / Low tiers |
| **Backtest** | Rebuild score at 10 Sep 2011, observe actual buying over next 90 days | 39.8% vs 69.2% retention |
| **Cohort analysis** | Month-by-month retention by first-purchase cohort | 24 cohorts, 13× heatmap |
| **Dashboard** | 5-page Streamlit app: Overview, Risk, Segments & Cohorts, Account Explorer, Methodology | `dashboard/app.py` |

## Data quality funnel

| Stage | Rows |
|---|---:|
| Raw rows (two annual sheets) | 1,067,371 |
| − Exact duplicate business rows | 34,337 |
| − Cancelled / adjustment invoices | 19,110 |
| − Non-positive quantity | 3,393 |
| − Non-positive price | 2,621 |
| **= Valid sales** | **1,007,910** (£20.46M) |
| − No Customer ID (guest rows) | 228,487 (£3.09M, 15.1%) |
| **= Customer-identified rows analysed** | **779,423** (£17.37M) |

**Decisions that matter:**
- Guest rows are excluded from customer analysis because you cannot compute RFM without a customer key. They are reported, not silently dropped.
- Dec 2011 has only 9 days of data, so all trend/monthly/cohort analysis stops at **Nov 2011**. The final risk snapshot still uses data through 9 Dec 2011.
- Duplicates are removed **before** cancellations so genuine line items are not double-counted.

## Headline findings

- **Revenue is concentrated.** The top 1% of customers = **32.0%** of lifetime revenue; top 10% = **63.9%**; top 20% = **77.2%**. Retention should be prioritised, not spread evenly.
- **Q4 seasonality is sharp.** Revenue peaks in November (£1.17M in 2010, £1.16M in 2011) and resets in January. Nov 2011 was 0.9% below Nov 2010 — flat, not growing.
- **Champions are 21.6% of active customers but 64.0% of trailing-12m revenue.**
- **Risk is concentrated, not uniform.** 1,562 High-risk accounts = **36.6% of active customers** but carry **£1.82M = 21.3% of active revenue at risk**.
- **The score is validated, not assumed.** In the backtest (scores on 10 Sep 2011, outcomes through 9 Dec 2011), High-risk accounts bought again at **39.8%** vs **69.2%** for Low risk — a **29.4 pp gap**. Average next-90-day revenue: **£356 vs £1,466**.
- **The biggest leak is the first-to-second purchase.** Average month-1 retention is **21.5%**; the curve then flattens around 16–20%, suggesting a large one-and-done group and a smaller loyal core.

## Risk score design (0–85 points)

| Component | Points | Rationale |
|---|---|---|
| **Recency** | >180d = 50 · 121–180d = 35 · 91–120d = 25 · 61–90d = 15 · 31–60d = 5 · ≤30d = 0 | Long silence is the strongest churn signal |
| **90-day revenue decline** | drop ≥50% = 35 · drop 25–50% = 20 · any drop = 10 · no prior-90d spend = 0 | Captures customers who are still buying but much less |
| **Tier** | High ≥35 · Medium 15–34 · Low <15 | Actionable three-tier triage |
| **Revenue at risk** | Trailing-12m revenue of High-risk accounts | Value exposed if no action is taken — **not** a forecast of lost revenue |

**Value is deliberately excluded from the risk tier.** A healthy, high-value customer should stay Low risk. Value is used separately to *rank* the High-risk list and calculate exposure. This keeps "risk" and "priority" conceptually clean.

## Key files

```
01-retention-control-tower/
├── src/
│   ├── config.py          # paths + snapshot dates
│   ├── etl.py             # raw Excel → clean parquet + data_quality.json
│   └── analysis.py        # SQL, features, RFM, risk, cohorts, backtest, charts
├── sql/
│   ├── monthly_kpis.sql
│   ├── country_summary.sql
│   └── customer_pareto.sql
├── dashboard/
│   └── app.py             # Streamlit dashboard
├── outputs/
│   ├── metrics.json       # single source of truth for headline numbers
│   ├── executive_summary.md
│   ├── figures/           # 6 PNGs
│   └── tables/            # 10+ CSVs (small, committed)
├── docs/                  # teach pack (this is your interview prep)
├── tests/                 # invariant tests
├── requirements.txt
└── README.md
```

## How to run

```bash
cd 01-retention-control-tower
python -m pip install -r requirements.txt
python src/etl.py          # ~40s, reads data/raw/online_retail_II.xlsx
python src/analysis.py     # ~25s, rebuilds tables, figures, metrics.json
streamlit run dashboard/app.py
```

Raw data lives in `data/raw/` and is **not committed** (see root `.gitignore`). Download it from the UCI link above or with `kagglehub.dataset_download("mashlyn/online-retail-ii-uci")`.

## Limitations (say these before an interviewer asks)

- **Observational, not causal.** The score flags risk; it does not prove a call or discount saves the account. Test interventions with a holdout group.
- **Public, older dataset.** 2009–2011 UK giftware wholesaler. Patterns are illustrative, not current benchmarks.
- **Rule-based score, not ML.** Transparent by design; a churn model could improve ranking but would need proper validation and monitoring.
- **90-day change is undefined when prior spend = 0** (shown as "—"), and can mislead for seasonal buyers.
- **Monetary includes postage/manual fees** (1.8% of identified revenue), so product margin is not represented.
- **No cost data**, so the dashboard does not compute ROI of retention actions.

## Source

Chen, D. (2012). *Online Retail II* [Dataset]. UCI Machine Learning Repository. DOI: 10.24432/C5CG6D.
