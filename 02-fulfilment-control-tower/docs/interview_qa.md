# Interview Q&A — Project 02

> 22 questions, grouped by difficulty. Cover the answer, then say it out loud in your own words.

## A. Framing

**1. Tell me about this project in 60 seconds.**
Olist is a Brazilian marketplace with about 99,000 orders across 8 tables. I joined them at order level, defined "late" as delivered after the promised date, and found 6.77% of delivered orders arrived late. Lateness is hugely damaging to reviews — 2.27 stars vs 4.29, and 37% of all 1-star reviews come from the 6.8% of orders that are late. I decomposed lateness into seller handoff and carrier transit, built state/category/seller scorecards, and shipped a 6-page Streamlit control tower. I also tested repeat purchase honestly: only a 0.36 pp gap.

**2. Why this dataset?**
It's a real multi-table relational dataset — orders, items, payments, reviews, customers, sellers, products — so it tests joins, grain and aggregation, not just a single flat file. It also has a natural business promise (the delivery date) to measure against.

**3. What was the hardest part?**
Getting the grain right and defining "late" defensibly. Payments, items, and reviews are all one-to-many with orders, so joining raw tables fans out the row count and inflates GMV. I aggregated each table to order level first. For lateness, comparing the full timestamp to the midnight promised date would mark almost everything "late"; comparing calendar dates matches the customer's actual promise.

## B. Data & cleaning

**4. Walk me through the data prep.**
Eight CSVs → one order-level table: orders + customers; payments summed by order; items rolled up (count, price, freight, earliest shipping deadline, dominant category/seller); reviews deduped to the latest answer per order (551 removed). Result: 99,441 orders, 112,650 item lines, 99.2% review coverage.

**5. Why did you dedupe reviews, and how?**
99,224 review rows cover only 98,673 orders — some orders have two reviews (customer updated). I keep the latest by `review_answer_timestamp` so each order contributes one score.

**6. How did you define "late"?**
Delivered calendar date > promised delivery date, both normalised to midnight. A delivery at 3pm on the promised day is on time. This is the customer's view. It gives 6,534 late of 96,470 delivered = 6.77%.

**7. What's the "on-time is early" quirk?**
Olist pads promised dates: average promised 24.4 days vs 12.6 actual, so on-time orders arrive ~13.5 days early. The late rate is low partly because estimates are generous. If the business shortened estimates, the late rate would rise — that's why I report promised vs actual days.

**8. How did you handle missing values?**
8 delivered orders have no delivery timestamp — excluded from delivery metrics. 775 orders have no item lines and 1 has no payment — kept in order counts but categories only exist for orders with items. Negative transit times (23) are timestamp noise, kept only in averages.

**9. Walk me through how you computed handoff vs transit days.**
From timestamps: approval = approved_at − purchase; handoff = carrier pickup − approved_at; transit = delivered to customer − carrier pickup. Late handoff = carrier pickup later than the earliest `shipping_limit_date` across the order's items.

## C. Findings

**10. What's your headline finding?**
Late delivery is concentrated in a small share of orders (6.8%) but produces 36.7% of all 1-star reviews. Late orders average 2.27 stars vs 4.29 on time. Even 1–3 days late drops the average to 3.29 and puts 1-star share at 25%.

**11. Is late delivery a seller or a carrier problem?**
Both. Late orders spend 27.9 days in carrier transit vs 8.0 for on-time orders, and 5.6 days in seller handoff vs 2.6. Late handoffs are 9% of orders and raise late risk from 5.4% to 20.8% (~3.9×), accounting for 27.8% of late orders. So handoff misses are a strong controllable early trigger; transit is the larger absolute delay.

**12. Why is the review effect credible but the repeat-purchase effect not?**
Reviews are left after delivery and describe the delivery itself, so the direction is clear. Repeat purchase is rare here (2.7% over 180 days) and is also driven by geography, category, price and habit. The repeat gap is only 0.36 pp (2.75% vs 2.39%) — I report it without claiming causation.

**13. How did you design the repeat-purchase analysis?**
Take each customer's first delivered order; check whether another delivered order occurs within 180 days; restrict to first orders purchased on/before 31 Mar 2018 so everyone has a full window. 62,297 mature customers. Compare on-time vs late first deliveries.

**14. What happened in 2018?**
Late rate spiked to 19.0% in Mar 2018 (up from ~3–5% in mid-2017), then fell sharply to 1.2% in Jun 2018 and stayed low-ish through Aug. Average review mirrored it: 3.81 in Mar, 4.31 in Jun–Aug. The operational recovery is a strong story.

**15. Which states and categories should operations focus on?**
States (≥300 orders): AL 21.4%, MA 17.4%, SE 15.2%. But RJ is the commercial priority: 12.1% late across 12,350 orders (R$2.06M GMV). SP is 4.5% on 40,494 orders. Categories: audio 11.9% late (344 orders), baby 8.1% among major categories, and office furniture has the lowest review (3.65) with 20.7-day average delivery and 27.5% late handoffs.

**16. How does the seller scorecard work?**
I aggregate delivered orders by dominant seller (largest price share), and rank only sellers with ≥30 orders (622 of 2,958). The scatter compares late-handoff rate (leading) with late-delivery rate (lagging); bubble size is order volume. It highlights small high-rate sellers and large high-volume sellers separately.

**17. What's the single best action you'd recommend?**
Put late handoffs on a daily exception report: 9% of orders are handed over after the seller deadline and they're ~4× more likely to be late. Pair that with a carrier review for RJ/Northeast. But test before scaling.

## D. Critique & judgment

**18. Isn't this all correlation?**
Yes — it's observational. Late delivery isn't randomly assigned; sellers with late handoffs may be small, far away, or shipping bulky goods. That's why I frame handoff and state findings as prioritisation signals and recommend a holdout test or switchback to measure an intervention.

**19. What's the biggest limitation?**
Public 2016–2018 data with no cost/margin, so GMV isn't profit and I can't value a late order. Seller rankings are noisy for low volume; repeat analysis has low power. And the 2018 recovery means the monthly pattern is historical, not current.

**20. How would you improve it?**
Bring margin and cost-to-serve; test handoff alerts with a holdout; model late-delivery risk at checkout (seller × state × category × buffer) and trigger proactive notifications; automate refresh and drift monitoring.

**21. Why a dashboard instead of just a report?**
The user is an ops team that needs to filter to their region, raise the volume threshold, and export a seller watchlist. The dashboard turns the analysis into a workflow — and the export button is the bridge to action.

**22. What did you learn?**
Grain first, then joins. And that the most valuable finding is often the one you're tempted to overstate — the repeat-purchase result — being honest about its size makes the rest of the analysis more credible.
