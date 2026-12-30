# 02 · E-commerce Fulfilment & Customer Experience Control Tower

**Role target:** Data Analyst (portfolio project 2 of 4)
**Stack:** Python (pandas, NumPy), DuckDB SQL, Matplotlib, Streamlit, Plotly
**Dataset:** [Olist Brazilian E-Commerce Public Dataset](https://www.kaggle.com/datasets/olistbr/brazilian-ecommerce) — 99,441 orders across 8 relational tables, Sep 2016 – Oct 2018 (Brazil, R$).
**Live app:** Streamlit Community Cloud (link added after deployment)

---

## The business problem

Olist is a Brazilian marketplace that connects small sellers to customers and promises a delivery date at checkout. When an order arrives late, customers leave bad reviews — but the operations team cannot tell **whether the problem is the seller's handoff, the carrier's transit, or a particular region or category**.

This project answers four operational questions:

1. **How reliable is delivery?** What share of orders arrive after the promised date, and how has that changed month to month?
2. **Where does lateness come from?** Seller handoff delay vs carrier transit delay.
3. **What does lateness do to the customer?** Review scores, 1-star share, and 180-day repeat purchase.
4. **Who should operations fix first?** State, category and seller scorecards that separate real problems from small-sample noise.

## What I built

| Layer | What it does | Output |
|---|---|---|
| **ETL (Python)** | Joins 8 Olist tables into one order-level table (99,441) + item-level table (112,650); dedupes reviews; builds all SLA features | `orders_enriched.parquet`, `items_enriched.parquet`, `data_quality.json` |
| **SQL (DuckDB)** | Monthly SLA KPIs, state scorecard, category scorecard, seller scorecard | 4 CSV tables |
| **Lateness analysis** | Delivery date vs promised date; buckets of days late; handoff/transit decomposition | 96,470 delivered orders · 6,534 late (6.77%) |
| **Experience impact** | Average review, 1-star share by lateness bucket; share of all 1-star reviews coming from late orders | 4.29 vs 2.27 stars · 6.8% of orders → 36.7% of 1-star reviews |
| **Repeat analysis** | First delivered order on-time vs late, then 180-day repeat purchase (mature cohort only) | 2.75% vs 2.39% (honest, small gap) |
| **Seller scorecard** | 2,958 sellers scored; ≥30 orders for rankings; late-handoff rate vs late-delivery rate | 622 sellers with ≥30 orders |
| **Dashboard** | 6-page Streamlit app: Overview, Delivery & SLA, Experience Impact, Geography & Categories, Seller Scorecard, Methodology | `dashboard/app.py` |

## Headline findings

- **Delivery is mostly reliable, but lateness is concentrated.** 6,534 of 96,470 delivered orders (6.77%) arrived after the promised date. Late orders took **34.0 days** end-to-end vs **11.0 days** on time, and arrived **10.6 days late** on average.
- **The late rate spiked then recovered.** It hit **19.0% in March 2018**, then fell to **1.2% in June 2018** — the operation can fix it.
- **Late delivery destroys reviews.** Average review: **4.29 on time vs 2.27 late** (a 2.02-star gap). 1-star share: **6.6% vs 52.5%**. Late orders are **6.8% of delivered orders but 36.7% of all 1-star reviews**. Even **1–3 days late** drops the average to **3.29** (24.9% 1-star).
- **Handoff discipline is a real early warning.** Orders the seller handed to the carrier **after the shipping deadline** arrive late **20.8%** of the time vs **5.4%** for on-time handoffs (≈3.9×). Those late handoffs are 9.0% of orders and account for **27.8%** of late deliveries.
- **Both stages contribute to lateness.** Late orders spend **27.9 days in carrier transit vs 8.0** (biggest absolute gap), and **5.6 days in seller handoff vs 2.6**.
- **Geography matters.** Worst late rates among states with ≥300 orders: **AL 21.4%**, MA 17.4%, SE 15.2%. The biggest commercial exposure is **RJ** (12.1% late across 12,350 orders, R$2.06M GMV); the largest market **SP** runs at 4.5% across 40,494 orders.
- **Category risk.** **Audio** has the highest late rate among categories with ≥300 orders (11.9%, 344 orders); among major categories (≥500 orders), **baby** is worst (8.1%). **Office furniture** has the lowest average review (**3.65**) driven by heavy, bulky items (avg delivery 20.7 days, 27.5% late handoffs).
- **Repeat purchase: honest null-ish result.** A late first delivery cuts 180-day repeat purchase from **2.75% to 2.39%** (0.36 pp) — real but small, because repeat buying is rare on Olist (2.72% overall). The review effect is far larger. **I do not claim late delivery drives churn on this data.**

## Definitions (the ones interviewers probe)

| Metric | Definition |
|---|---|
| **Delivered** | `order_status = 'delivered'` and a delivery timestamp and promised date exist → **96,470** orders |
| **Late** | delivered **calendar date** > promised delivery date (both normalised to midnight) → **6,534** orders |
| **Late rate** | late ÷ delivered |
| **Delivery days** | delivered timestamp − purchase timestamp |
| **Promised days** | promised date − purchase date (avg 24.4 days — Olist pads its estimates) |
| **Handoff days** | carrier pickup − payment approval |
| **Transit days** | delivered to customer − carrier pickup |
| **Late handoff** | carrier pickup > the order's earliest seller `shipping_limit_date` |
| **Review** | `review_score` 1–5, one per order (latest answer kept; 551 duplicate rows removed); 99.2% coverage |
| **Repeat (180d)** | first delivered order per `customer_unique_id`, purchased ≤ 31 Mar 2018; another delivered order within 180 days |

## Key files

```
02-fulfilment-control-tower/
├── src/
│   ├── config.py          # paths + analysis constants
│   ├── etl.py             # joins 8 Olist CSVs → order/item tables + quality audit
│   └── analysis.py        # DuckDB SQL, lateness buckets, handoff, repeat, figures, metrics.json
├── sql/
│   ├── monthly_kpis.sql
│   ├── state_performance.sql
│   ├── category_performance.sql
│   └── seller_scorecard.sql
├── dashboard/app.py       # 6-page Streamlit dashboard
├── outputs/
│   ├── metrics.json
│   ├── executive_summary.md
│   ├── figures/           # 6 PNGs
│   └── tables/            # 9 CSVs (small, committed)
├── docs/                  # teach pack, interview Q&A, demo script, quiz
├── tests/                 # invariant tests
├── requirements.txt
└── README.md
```

## How to run

```bash
cd 02-fulfilment-control-tower
python -m pip install -r requirements.txt
python src/etl.py          # ~16s
python src/analysis.py     # ~10s; rebuilds tables, figures, metrics.json
streamlit run dashboard/app.py
```

Raw CSVs live in `data/raw/` and are **not committed** (root `.gitignore`). Source: `kagglehub.dataset_download("olistbr/brazilian-ecommerce")`. The 58MB geolocation table is not needed.

## Limitations (say these before an interviewer asks)

- **Observational, not causal.** Late delivery is not randomly assigned; sellers with late handoffs may be small, distant, or shipping bulky items. A holdout test or switchback would be needed to size an intervention.
- **Public, historical data (2016–2018).** Marketplace mix and logistics have changed; findings are a template, not current benchmarks.
- **No cost or margin data.** GMV in R$ ≠ profit. We cannot value the margin lost on a late order.
- **Small-sample noise in seller rankings.** Sellers with <30 orders are excluded from scorecards; a 30-order seller at 25% late could be bad luck. The dashboard exposes the threshold.
- **Repeat purchase analysis has low power** (overall 180-day repeat rate 2.7%).
- **8 delivered orders lack a delivery timestamp** and are excluded from delivery metrics; 23 negative transit times are timestamp noise and are kept only in averages.
- **September–October 2018 are partial** and excluded from the monthly trend window (Jan 2017 – Aug 2018).

## Source

Olist Brazilian E-Commerce Public Dataset (Kaggle: `olistbr/brazilian-ecommerce`), CC BY-NC-SA 4.0.
