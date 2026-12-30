# Demo Script — Project 01 (5 minutes)

> Practise this out loud twice. Every sentence is short enough to say without notes.

## 0. Setup (before the call)
```bash
cd 01-retention-control-tower
streamlit run dashboard/app.py
```

## 1. Open on Overview (60 seconds)

"Let me show you a project I built on two years of UK online retail transactions — just over a million rows.

The business problem was simple: the company has about 5,900 identified customers, but no dependable view of who is slipping away and how much revenue that puts at risk.

I cleaned the data in Python — deduped, removed cancellations and non-positive values, and separated the 15% of revenue that has no customer ID. Then I loaded it into DuckDB for SQL analysis and built the dashboard on top.

On this first page: £17.4 million identified revenue, roughly 4,260 active customers in the last 12 months, and — the number I'd lead with — **£1.82 million, or 21% of active revenue, sits behind high-risk accounts**."

*Point at the trend chart.* "Revenue peaks every November and resets in January. The last complete month, November 2011, was about flat versus November 2010. I excluded December 2011 because only nine days of data exist — otherwise it looks like a collapse."

## 2. Retention & Risk (90 seconds)

"Every active customer gets a simple 0-to-85 risk score: up to 50 points for recency, up to 35 for a drop in 90-day revenue. No value in the score — a healthy big customer should be low risk. Value is used afterwards to rank the call list and calculate exposure.

The split: 1,562 High risk, 624 Medium, 2,078 Low. High risk is about a third of customers but only about a fifth of revenue — so this is targeted, not a blanket alarm.

The part I'd highlight is the backtest. I froze the clock at 10 September 2011, scored everyone using only data up to that date, then checked who actually bought again in the following 90 days. High-risk accounts renewed at **39.8%**; low-risk at **69.2%**. That's a 29-point gap, and average follow-on revenue was about £356 versus £1,466.

*Scroll to the account list.* "Then this list is what the retention team would actually use: highest-value high-risk accounts first, and a CSV export to push into a CRM."

## 3. Segments & Cohorts (60 seconds)

"Here's where value sits. Champions are 22% of active customers but 64% of trailing-12m revenue. Across all customers, the top 20% drive 77% of lifetime revenue — retention should be prioritised.

And the cohort heatmap shows where customers leak: average month-1 retention is 21.5%, then it flattens around 16–20%. The biggest drop is between the first and second purchase. Caveat: this is a wholesaler, so customers buy a few times a year — 21% in any given month doesn't mean 79% never return."

## 4. Account Explorer (30 seconds)

"Finally, the account explorer. Filter by risk tier, RFM segment, country, minimum revenue. Every filter updates the KPIs and the list, and you can export exactly what's on screen. This is the piece that turns analysis into a workflow."

## 5. Close (20 seconds)

"So the deliverables are: a documented cleaning funnel, SQL and Python analysis, a backtested risk score, cohort analysis, and a dashboard a non-technical team can use. What I'd do next is test the retention actions with a holdout group and bring margin into the value calculation."

## If you only have 2 minutes
Do **Overview KPIs → risk tiers → backtest result → account explorer export**. Skip cohorts.

## Likely interruptions and one-line answers
- **"Why a rule-based score, not ML?"** → "The deliverable is a transparent operating rule; I backtested it and it separates 39.8% vs 69.2%. A churn model is phase 2 and would compete against this benchmark."
- **"Is it causal?"** → "No — it ranks risk. Causality needs a holdout test, which I'd propose before scaling any intervention."
- **"What's revenue at risk?"** → "Trailing-12m revenue of High-risk accounts — exposure, not a forecast."
