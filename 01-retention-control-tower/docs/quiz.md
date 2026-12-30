# Quiz — Project 01

Answer from memory first, then check. Target: 9/10.

**1.** The raw dataset has 1,067,371 rows; 779,423 rows go into the customer analysis. Give two reasons why rows were removed.
**2.** What is the "Dec 2011 trap" and how did you handle it?
**3.** Why are rows without a Customer ID still kept in the valid-sales table?
**4.** Why did you use rank-based quintiles for RFM instead of cutting raw values at 20% percentiles?
**5.** Define "active customer" in this project.
**6.** Recency alone is worth 50 points and decline 35. Explain the business logic of that weighting.
**7.** Why is monetary value excluded from the risk score? What is it used for instead?
**8.** What exactly is "revenue at risk"? Is it a forecast?
**9.** In the backtest, what date was the score built from, over what window were outcomes observed, and what was the renewal gap between High and Low risk?
**10.** What is the main retention insight from the cohort heatmap, and what caveat must you state when interpreting it?

---

## Answers

1. **Duplicates** (34,337), **cancellations** (19,110), **non-positive quantity** (3,393) and **non-positive price** (2,621) removed during cleaning; **missing Customer IDs** (228,487 rows) excluded from the customer-level table afterwards. Any two of these, with the correction explanation that the 228k are removed *after* the valid-sales stage.
2. December 2011 contains only 9 days of transactions. Including it would make revenue appear to collapse. Trend, monthly KPIs and cohorts stop at **November 2011**; the risk snapshot still uses all data through 9 Dec 2011.
3. They are real sales and belong in total revenue (£3.09M, 15.1%). They're only excluded from customer-level metrics because RFM/cohorts need a customer key. Excluding them from the valid table would understate the business.
4. Frequency has heavy ties — about a quarter of active customers have exactly one order. Ranking before cutting distributes customers evenly across 1–5 (20% each) and avoids `qcut` failing on duplicate bin edges.
5. A customer with at least one order in the trailing 365 days before the snapshot (9 Dec 2011). Here: 4,264 customers, £8.58M trailing-12m revenue. Lapsed: 1,614 customers.
6. Long silence is the strongest and most reliable signal that a relationship is weakening; 90-day decline is an early-warning signal but noisier. So recency gets the larger share. The weights are explicit business judgement, open to challenge and easy to test.
7. If value were in the score, every big healthy customer would be flagged high risk. Value is instead used to **rank** the High-risk list and compute **revenue at risk**, keeping "risk" and "priority" separate.
8. The **trailing-12-month revenue of High-risk accounts** — the value exposed if no action is taken. It is **not** a probability-weighted forecast of lost revenue.
9. Score built from data up to **10 Sep 2011 23:59:59**; outcomes observed **11 Sep – 9 Dec 2011** (90 days). Renewal: **39.8% High vs 69.2% Low**, a **29.4 percentage-point** gap.
10. Average month-1 retention is **21.5%**, then it flattens around 16–20% — the biggest leak is between the first and second purchase. Caveat: this is a wholesaler where customers buy a few times a year, so monthly retention is not the same as "79% never come back"; later cohorts have shorter observation windows and blank cells.

## Score yourself
- 9–10: interview-ready.
- 7–8: reread the teach pack sections 5–7 and retake.
- ≤6: redo the quiz after reading the teach pack and running the pipeline once.
