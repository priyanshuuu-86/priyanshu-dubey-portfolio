# Quiz — Project 02

Answer from memory first, then check. Target: 9/10.

**1.** How many orders are in the raw Olist orders table, and how many are in your delivery analysis? Why the difference?
**2.** Why did you aggregate payments and items before joining them to orders?
**3.** How did you define "late", and why calendar dates rather than timestamps?
**4.** Why is the late rate only 6.77% when some orders take 30+ days? What's the "padded promise" insight?
**5.** How did you dedupe reviews, and why does it matter?
**6.** What is the review impact of a late delivery (average score and 1-star share, on time vs late)?
**7.** Late orders are what share of delivered orders, and what share of all 1-star reviews?
**8.** Compare seller handoff and carrier transit for late vs on-time orders. Which is the "early warning" metric, and what are its numbers?
**9.** In the repeat-purchase analysis, what is the design and the result? What caveat must you state?
**10.** Why is "seller is late" not necessarily the seller's fault? Give two confounders and the experiment you'd run.

---

## Answers

1. **99,441 orders** raw; **96,470** in delivery analysis. Difference: not delivered (shipped/canceled/etc.) and 8 delivered orders missing a delivery timestamp (or promised date).
2. Payments and items are one-to-many with orders. Joining raw would fan out rows and double-count revenue/orders. Aggregating to order grain (sum payments, roll up items) keeps one row per order.
3. Delivered calendar date > promised delivery date, both normalised to midnight. Promised dates are midnight dates; comparing full timestamps would mark an order delivered at 10am on the promised day as late, which contradicts the customer's promise.
4. Olist promises **24.4 days on average** but delivers in **12.6**, so on-time orders arrive ~13.5 days early. The estimate has a large buffer; the late rate measures breaches, not how close to the edge deliveries run.
5. **99,224 review rows cover 98,673 orders** — keep the latest review per order by `review_answer_timestamp`, removing **551** duplicates. Otherwise orders with updated reviews would be double-weighted in averages.
6. **4.29 stars on time vs 2.27 late**; 1-star share **6.6% vs 52.5%**; 5-star 61.9% vs 16.2%.
7. Late orders = **6.77%** of delivered orders, but produce **36.7%** of all 1-star reviews (3,431 of 9,351).
8. Late vs on-time: handoff **5.6 vs 2.6 days**, transit **27.9 vs 8.0 days**. Early-warning metric: **late handoff** (carrier pickup after seller's shipping deadline) — 20.8% of those orders arrive late vs **5.4%** for on-time handoffs (≈3.9×), and they account for **27.8%** of late deliveries.
9. First delivered order per customer (purchased on/before 31 Mar 2018, 62,297 mature customers); repeated = another delivered order within 180 days. On-time **2.75%** vs late **2.39%** (0.36 pp gap); overall repeat 2.72%. Caveat: observational, low base rate (low power), confounded by geography/category/habit — report as association, not causation.
10. Sellers with late handoffs may be small, far from customers, shipping bulky/heavy items, or concentrated in high-latency states; these factors also raise late-delivery rates independently. Experiment: **randomised holdout or switchback** on handoff alerts/shipping-limit changes, measuring late rate and review as outcomes (and likely repeat purchase over a longer window).

## Score yourself
- 9–10: interview-ready.
- 7–8: reread teach pack sections 4–6 and retake.
- ≤6: redo the quiz after reading the teach pack and running the pipeline once.
