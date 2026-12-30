# Teach Pack 01 · Revenue-at-Risk & Customer Retention Control Tower

> Read this once end-to-end (about 25 minutes), then practice the demo script out loud twice. Everything you need to defend this project in an interview is here.

## 1. The 60-second story

> "I took two years of UK online retail transactions — over a million rows — and built a retention control tower. I cleaned the data, built customer features at a fixed snapshot date, and scored every active customer with a transparent risk score based on recency and 90-day revenue decline. The score flags 1,562 high-risk accounts holding £1.82M of trailing revenue. Crucially, I backtested it: scored customers in September, then checked whether they actually bought again by December. High-risk accounts renewed at 39.8% vs 69.2% for low-risk — a 29-point gap. Then I wrapped it in a Streamlit app so a retention team can filter and export the call list."

That's the whole project. Everything else is detail.

## 2. Why this project exists (business logic)

A wholesale business has a small number of customers who buy repeatedly. If a big account goes quiet, revenue drops — but nobody notices until the quarter is over. The business needs:
- a **single definition of an active customer** (bought in the last 12 months),
- a **priority list** ranked by value at risk,
- **evidence the list is meaningful** (the backtest),
- a tool the retention team can actually use.

That's the difference between "I made charts" and "I built an operating tool". Say that in the interview.

## 3. Data: what's in it and what you did

**Source:** UCI Online Retail II — every invoice line for a UK-based online giftware wholesaler, 1 Dec 2009 – 9 Dec 2011. Two Excel sheets (year 2009–2010, year 2010–2011).

**Columns used:** Invoice, StockCode, Description, Quantity, InvoiceDate, Price, Customer ID, Country.

**Cleaning funnel (memorise the logic, not the exact digits):**
1. **Exact duplicates** — the raw file has ~34k duplicate business rows across the two sheets. Drop them before anything else so you don't double-count.
2. **Cancellations** — Invoice starts with "C" and Quantity is negative. Remove: they're refunds, not revenue.
3. **Non-positive quantity / price** — stock adjustments, bad-debt adjustments, free items. Remove.
4. **Missing Customer ID** — 228,487 rows (£3.09M, 15.1% of valid revenue). Keep in the valid-sales table, exclude from customer analysis, and disclose the number.

Why that order? Dedupe first, because a duplicated cancelled line is still a cancelled line — but you want the funnel to add up. Every step is recorded in `outputs/tables/data_quality.json`.

**The "Dec 2011 trap":** the last month only has 9 days of data. If you chart monthly revenue including Dec 2011, it looks like a catastrophic 80% collapse. It isn't — the month is incomplete. So every trend and cohort uses complete months only (through Nov 2011), while the snapshot uses everything through 9 Dec 2011. **This is one of the best things to mention in an interview** — it shows you look at the data before charting it.

## 4. Feature engineering at a fixed snapshot

**Snapshot:** 9 Dec 2011 23:59:59 (last transaction). Recency counts as of 10 Dec 2011. A point-in-time snapshot means every feature uses only data available up to that moment — no leakage.

For each customer:
- **Recency (days)** = 10 Dec 2011 minus last purchase date.
- **Freq 12m** = distinct invoices in the trailing 365 days.
- **Monetary 12m** = revenue in the trailing 365 days.
- **Last 90d revenue** vs **Prior 90d revenue** = momentum. 90-day change = (last / prior − 1) × 100; undefined when prior = 0.
- **Active base** = customers with ≥1 order in trailing 12 months = **4,264** customers, **£8.58M** trailing revenue.
- **Lapsed** = 1,614 customers with no order in 12 months; they carry **£1.29M** of historic revenue and are excluded from active scoring but not forgotten.

## 5. RFM scoring — the interview answer

"I scored each active customer 1–5 on Recency, Frequency and Monetary using **rank-based quintiles**, so exactly 20% of customers land in each bucket. I used rank-then-cut rather than value-based cutpoints because of ties — 25% of customers have frequency = 1, and raw `qcut` on tied values fails or creates unbalanced buckets. Recency is reversed so 5 = most recent."

Then segments by explicit rules, e.g.:
- **Champions** = R≥4, F≥4, M≥4 (21.6% of customers, 64.0% of revenue)
- **Can't Lose Them** = R≤2, M≥4 (352 customers, £0.84M)
- **At Risk (RFM)** = R≤2, F≥3
- **Hibernating** = R≤2, F≤2
- **New / Recent** = R≥4, F=1

An interviewer may ask: "Why is RFM not enough?" Answer: RFM is *descriptive*; it tells you who is valuable and cool, but it doesn't give a clean triage, and it double-counts value. My risk score turns the same signals into an **operational priority** and I **validate** it with a backtest.

## 6. The risk score (0–85 points) — why it's designed this way

```
Recency (max 50):   >180d 50 | 121–180d 35 | 91–120d 25 | 61–90d 15 | 31–60d 5 | ≤30d 0
Decline (max 35):   drop ≥50% 35 | drop 25–50% 20 | any drop 10 | no prior spend 0
Tier:               High ≥35 | Medium 15–34 | Low <15
Revenue at risk = trailing-12m revenue of High-risk accounts
```

Three design decisions to be able to defend:

1. **Why not include value in the score?** Because a healthy, high-value customer should stay Low risk. If you add value points, every top customer becomes "at risk" — which is nonsense. Value is a *separate* axis: risk answers "is this relationship weakening?", value answers "how much does it matter?". Multiplying them gives priority.
2. **Why these weights?** They encode a simple business judgement: silence for six months is a harder signal than any single decline, so recency carries 50 of 85. Most Head-of-Retention people would agree with that ordering. It's transparent enough to argue with — that's the point.
3. **Why not a machine-learning churn model?** At this stage the deliverable is an *operating rule* the business can understand and trust. With 12 months of history and no labels, a supervised model would need careful labelling and validation (see the DS project for that). I'd propose a churn model as phase 2 and compare it against this benchmark.

## 7. The backtest — the slide that wins interviews

**Design:**
- Freeze the clock at **10 Sep 2011 23:59:59**. Rebuild every feature and the score using data **only up to that date**.
- Observe actual purchases from **11 Sep to 9 Dec 2011** (90 days).
- Outcome: did the customer buy at all in the window? How much?

**Result:**
| Tier (as of 10 Sep) | Customers | Bought again in next 90d | Avg next-90d revenue |
|---|---:|---:|---:|
| High | 2,669 | **39.8%** | **£356** |
| Medium | 517 | 66.7% | £764 |
| Low | 1,127 | **69.2%** | **£1,466** |

**29.4 percentage-point gap.** That's the sentence to memorise: *"The score was built in September and it predicted who would buy again by December."*

**Curveball questions you should expect:**
- *"Isn't that just because High-risk customers were already lapsed?"* — Partly; recency is in the score, and that's legitimate. The 90-day decline component adds signal for customers who are *still* buying but slowing. If you want to be sharp: "The score is deliberately leading — recency is the earliest reliable signal."
- *"What about class imbalance / accuracy?"* — We're not classifying; we're ranking. Retention is measured as a rate per tier, not accuracy. If you converted it to classification, you'd need precision/recall and a cost matrix.
- *"Why 90 days?"* — It matches the business's replenishment cycle and aligns with the recency thresholds. I'd test 60/120 days as sensitivity.
- *"Is the gap causal?"* — No. It shows association and ranking power, not that an intervention saves the account. That needs a holdout test.

## 8. Cohort retention — how to read the heatmap

- Rows = customers grouped by the month of their **first purchase** (24 cohorts, Dec 2009 – Nov 2011).
- Columns = months since first purchase (0–23).
- Cell = % of the cohort that placed at least one order in that month.
- **Month 0 is 100% by definition.** Later months for recent cohorts are blank — you cannot observe them yet.
- **Result:** month-1 retention averages **21.5%**; it flattens around 16–20% and nudges up at month 11–12 (holiday season). The huge drop after purchase 1 is the single biggest retention lever.

**Careful phrasing:** this is *monthly* retention of a *wholesaler* — many customers buy a few times a year, not monthly. The 21% does not mean 79% churn forever; it means only 21% buy in any given month. Say that before an interviewer pokes at it.

## 9. The dashboard

Five pages: **Overview** (KPIs + trend), **Retention & Risk** (tier charts, backtest, priority list, plays), **Segments & Cohorts** (RFM bars, Pareto, heatmap, curve), **Account Explorer** (filters, metrics, CSV export), **Methodology** (funnel, definitions, formulas, limitations, reproduce).

Design choices to mention: consistent risk colours (red/amber/teal), read-only public data with customer IDs prefixed `CUST-`, CSV export for CRM hand-off, every page leads with the "so what".

## 10. What I'd say if asked "What would you improve?"

- Add **margin**, not just revenue, to value at risk.
- **Test interventions with a holdout group** to move from correlation to causality.
- **Replace the rule-based score with a churn model** and compare against the current benchmark on the same backtest.
- **Automate data refresh** (currently a batch pipeline run manually) and add drift monitoring.
- The 15.1% guest revenue is invisible to customer analytics — propose capturing customer IDs at checkout.

## 11. Glossary you must know cold

- **RFM** — Recency, Frequency, Monetary value.
- **Pareto / 80-20** — a small share of customers drives most of the value.
- **Cohort** — a group sharing a start event (here, month of first purchase).
- **Point-in-time / no leakage** — features use only information available at the snapshot date.
- **Backtest** — evaluate a score built on past data against what actually happened afterwards.
- **Trailing 12 months (TTM)** — the last 365 days of data ending at the snapshot.
- **Decile / quintile** — 10 / 5 equal groups.
- **AOV** — average order value.
