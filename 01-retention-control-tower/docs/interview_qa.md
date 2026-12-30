# Interview Q&A — Project 01

> 25 questions, grouped by difficulty. Cover the answer, then say it out loud in your own words.

## A. Opening / framing

**1. Tell me about this project in 60 seconds.**
Two years of UK online retail transactions, over a million rows. I cleaned them, built customer features at a fixed snapshot, and scored 4,264 active customers with a transparent risk score based on recency and 90-day revenue decline. 1,562 high-risk accounts carry £1.82M of trailing revenue. I backtested the score — it was built in September and predicted December behaviour: 39.8% renewal for High risk vs 69.2% for Low. Then I shipped a five-page Streamlit dashboard with a filterable, exportable call list.

**2. Why did you choose this dataset?**
It's real, messy, transactional, and has the two ingredients retention work needs: customer IDs and dates, over two years. That's enough to build cohorts and a proper point-in-time backtest, which a synthetic dataset can't teach.

**3. What was the hardest part?**
Making the analysis *valid* rather than just *pretty*. Two things: (1) the partial December 2011 month would have made the trend chart look like a collapse, so I had to define complete months; (2) designing the score and backtest so nothing leaks from the future into the snapshot. Getting the backtest honest was the real work.

## B. Data cleaning

**4. Walk me through your data cleaning.**
Deduped exact duplicate business rows (34,337); removed cancellations where Invoice starts with C (19,110); removed non-positive quantity (3,393) and price (2,621); kept rows with no Customer ID in a separate "valid sales" table (228,487 rows, £3.09M, 15.1% of revenue) but excluded them from customer-level analysis. Result: 779,423 identified-customer lines, 5,878 customers, 41 countries.

**5. Why remove duplicates before cancellations?**
If dedupe runs first, the funnel is clean and you never double-count a cancellation. Also, the two yearly sheets overlap in some rows; if you skip dedupe you'd inflate both revenue and order counts.

**6. Isn't dropping 15.1% of revenue a problem?**
It's a documented scope decision, not a silent drop. Customer-level metrics need a customer key; guest revenue is reported separately in the dashboard's methodology page. I'd recommend capturing customer IDs at checkout to fix it at source.

**7. How did you handle negative quantities or zero prices?**
Removed them before customer analysis. Negative quantities are returns/cancellations or stock adjustments; zero prices are free samples or adjustments. Keeping them would make "revenue" meaningless.

**8. Did you find any weird data?**
Yes: Dec 2011 only has 9 days of data; some customers are wholesalers with hundreds of orders; 24,000+ orders belong to guests; and quantities per line can be huge (wholesale cartons). All are documented and handled by the funnel or by the aggregate view.

## C. Features & RFM

**9. What is your snapshot date and why?**
End of day 9 Dec 2011 — the last transaction. Recency is measured from 10 Dec 2011. Everything in the feature table uses only data up to the snapshot, which is what makes the backtest trustworthy.

**10. How did you compute recency?**
Snapshot date minus the customer's last purchase date, in days. Normalising both dates to midnight avoids time-of-day noise.

**11. Explain your RFM scoring.**
For each active customer I rank Recency, Frequency, and Monetary across the active base and cut into five equal groups with `qcut`. Recency is reversed so recent = 5. I used rank-then-cut because frequency has heavy ties (many customers order once), and cutting raw values would give unbalanced buckets or errors.

**12. Why is frequency "distinct invoices"?**
An invoice can have many product lines. Counting distinct invoices gives the number of purchase occasions, which is what repeat-buying means.

**13. Which RFM segment matters most?**
Champions: 21.6% of active customers but 64.0% of trailing-12m revenue. Also "Can't Lose Them" — 352 customers, £0.84M, recent-ish but declining. Those are the two segments a retention lead asks about first.

**14. What's the difference between RFM and your risk score?**
RFM is descriptive — where value sits. The risk score is operational — who needs action now. It uses recency and 90-day momentum only, excludes value, and is backtested. Value is a separate ranking axis for prioritisation.

## D. Risk score & backtest

**15. Why not include monetary value in the risk score?**
Because a healthy, high-value customer should not be labelled "at risk". Mixing value into risk makes every top customer high risk. I use value separately to rank the High-risk list and to size revenue at risk.

**16. Why these weights?**
Recency carries 50 of 85 points because prolonged silence is the strongest and most reliable churn signal. The 90-day decline carries 35 to capture customers who are still buying but slowing — an early warning. The judgment is transparent enough to debate, which is what a business needs.

**17. Define "revenue at risk". Is it a forecast?**
No. It's the trailing-12-month value of High-risk accounts — the exposure if nothing is done. A forecast would need a probability and a loss assumption.

**18. Walk me through the backtest.**
Freeze at 10 Sep 2011, rebuild everything from data up to that date, score all active customers. Then look at actual purchases from 11 Sep to 9 Dec. High-risk accounts bought again at 39.8% (2,669 accounts) vs 69.2% for Low risk (1,127) and 66.7% for Medium. Average next-90-day revenue was £356 vs £1,466. Gap: 29.4 pp.

**19. Is that gap just because High-risk customers were already lapsed?**
Recency is part of the score, so of course lapsed customers are in High risk — that's a true signal. The decline component adds value for customers who were still active in the prior 90 days. The score's job is to rank; it does that with a large gap.

**20. Could the backtest be overfit?**
We didn't tune thresholds on the backtest — the design came from business logic. But a stronger version would use a second time window (e.g. score in June, observe Jul–Sep) to check stability. I'd also test 60- and 120-day windows.

**21. What's a "good" retention gap?**
There's no universal threshold. What matters is separation and lift: a 29 pp gap and roughly 4× difference in forward revenue is practically useful for prioritisation. I'd validate against a random ranking and against the RFM segments as benchmarks.

## E. Cohorts

**22. How do you read the cohort heatmap?**
Rows are first-purchase cohorts; columns are months since first purchase; cells are the share of that cohort buying in that month. Month 0 is 100%. Only observed months are shown.

**23. What's the insight?**
Month-1 retention averages 21.5%, then flattens around 16–20%. The big leak is between purchase 1 and 2. Also a seasonal bump around month 11–12 — holiday repeat buying.

**24. Is 21% month-1 retention bad?**
For a monthly-subscription business it would be terrible; for a wholesale giftware company where customers buy a few times a year, it's expected. That's exactly why you state the business model before interpreting the number.

## F. Dashboard, business, and judgment

**25. What would you do next with this analysis?**
Three things: test the recommended actions with a holdout group so we learn incremental impact; bring margin into value at risk; and compare this rule-based score with a churn model on the same backtest. Also automate the refresh and capture customer IDs for the 15.1% guest revenue.

**Bonus: "What did you learn?"**
That cleaning and validation take longer than charting, and that a defensible simple score beats a flashy unvalidated model. Also that choosing the right cut-off (complete months) changes the story dramatically.
