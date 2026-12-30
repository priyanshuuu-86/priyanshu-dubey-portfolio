# Demo Script — Project 02 (5 minutes)

> Practise out loud twice. Every sentence is short enough to say without notes.

## 0. Setup
```bash
cd 02-fulfilment-control-tower
streamlit run dashboard/app.py
```

## 1. Overview (60 seconds)

"This is my fulfilment and customer-experience control tower, built on the Olist Brazilian marketplace dataset — about 99,000 orders across eight relational tables.

The business question: Olist promises a delivery date at checkout. When it slips, who gets hurt and where should operations act?

I joined the tables at order level, defined lateness as delivered after the promised calendar date, and found **6.77% of delivered orders arrive late** — 6,534 orders.

The number I'd lead with is on the right: those late orders are only **6.8% of orders but produce 37% of all 1-star reviews**. Average review is **2.27 for late orders versus 4.29 on time**.

The trend tells a second story: late deliveries spiked to **19% in March 2018** and then fell to **1.2% by June** — the operation can clearly recover."

## 2. Delivery & SLA (90 seconds)

"Here's the chain: purchase → payment approval → seller hands to carrier → carrier delivers.

Late orders spend **27.9 days in transit versus 8.0** for on-time orders, and **5.6 days in seller handoff versus 2.6**. So transit is the bigger absolute delay — likely carrier routes and distance to the North and Northeast.

But look at this: orders where the seller handed over the parcel **after the shipping deadline** arrive late **20.8% of the time, versus 5.4%** when handed over on time — roughly four times the risk. Those late handoffs are 9% of orders and explain **27.8% of late deliveries**.

That's an actionable early-warning metric: put missed handoffs on a daily exception report.

*Scroll to lateness buckets.* "One detail worth noticing: even one to three days late drops the average review to 3.29 and puts one-star share at 25%. The damage is front-loaded. And beyond a week late, roughly two in three orders get one star."

## 3. Experience Impact (60 seconds)

"Two outcomes: the review and repeat purchase.

Reviews: 4.29 vs 2.27. That's a two-star gap, and 1-star share goes from 6.6% to 52.5%.

Repeat purchase is where I'd be careful. I took each customer's first delivered order and checked whether they bought again within 180 days, using only customers old enough to have a full window — about 62,000. On-time first delivery repeats at **2.75%**, late at **2.39%** — a real but small 0.36 point gap, because repeat buying is rare on Olist overall. So I don't claim late delivery causes churn; the well-evidenced effect is on reviews."

## 4. Geography & Categories (45 seconds)

"States: the worst late rates among states with 300+ orders are **AL at 21%**, MA 17%, SE 15%. But the biggest commercial exposure is **RJ** — 12,350 orders at 12.1% late, over R$2M of GMV. SP, the biggest market, is fine at 4.5%.

Categories: **audio** is the worst late rate among categories with 300+ orders at 11.9%, and **baby** among the major categories at 8%. **Office furniture** has the lowest reviews — 3.65 — driven by bulky items, 20-day deliveries and a quarter of orders handed over late."

## 5. Seller Scorecard (45 seconds)

"This is the list an ops team would actually use. There are 622 sellers with at least 30 delivered orders; I can raise or lower that threshold.

Each bubble is a seller: x-axis is late handoff rate, y-axis is late delivery rate, bubble size is order volume. Upper-right points are the clear problem sellers. But volume matters: a seller with 30% late on 70 orders is very different from a large seller at 10% late on 1,700 orders — that's 170 late orders.

I can filter by minimum late rate, inspect the table, and export the filtered list as CSV."

## 6. Close (20 seconds)

"So the deliverables are: a documented multi-table ETL, SQL and Python analysis, an operational decomposition of lateness, an honest experience-impact analysis, seller/state/category scorecards, and a dashboard with export. Next I'd test handoff alerts with a holdout and bring margin into the value calculation."

## If you only have 2 minutes
**Overview KPIs → 4.29 vs 2.27 → handoff 20.8% vs 5.4% → seller watchlist export.**

## Likely interruptions and one-line answers
- **"Seller or carrier problem?"** → "Both. Late orders: transit 27.9 vs 8.0 days, handoff 5.6 vs 2.6. Late handoffs are 9% of orders but explain 28% of late deliveries."
- **"What about repeat purchase?"** → "2.75% vs 2.39% — a 0.36 pp gap, honest but small. Review damage is the credible, large effect."
- **"Causal?"** → "No — observational. I'd run a holdout or switchback before scaling an intervention."
