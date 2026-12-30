# Teach Pack 02 · E-commerce Fulfilment & Customer Experience Control Tower

> Read once end-to-end (~25 min), then practise the demo script twice. Everything you need to defend this project is here.

## 1. The 60-second story

> "Olist is a Brazilian marketplace — like an Amazon for small sellers. I joined eight tables covering about 99,000 orders into one order-level table, defined 'late' as delivered after the promised date, and found 6.77% of delivered orders arrived late. The interesting part is what lateness does: late orders average 2.27 stars vs 4.29 on time, and while they're only 7% of orders they produce 37% of all 1-star reviews. I then broke lateness down by stage — seller handoff versus carrier transit — and built state, category and seller scorecards plus a Streamlit app so operations can filter and export a watchlist. I also checked whether late first deliveries lose repeat customers: the gap is only 0.36 percentage points, so I report it honestly and don't overclaim."

## 2. Business logic — why this project exists

A marketplace's promise is the delivery date. When it slips, the customer punishes the *platform* with a 1-star review, even though the platform doesn't own the trucks. Operations needs a control tower:
- **How often do we break the promise?** (late rate)
- **Where does delay start?** (seller handoff vs carrier transit)
- **What does it cost in customer experience?** (reviews; repeat purchase if measurable)
- **Who do we call first?** (state, category, seller scorecards with volume weights)

That framing is what makes it a **Data Analyst** project with real operational judgment — not a pile of joins.

## 3. The data model — what joins to what

Eight tables at **order grain**:
- `orders` — the spine (99,441): status, purchase / approval / carrier pickup / customer delivery / promised date.
- `customers` — `customer_id` → `customer_unique_id` (a *person* can place several orders; the key for repeat analysis), state, city.
- `order_items` — one row per item (112,650): price, freight, seller, product, `shipping_limit_date`.
- `order_payments` — one row per payment installment (103,886) → **sum** to order value.
- `order_reviews` — 99,224 rows but only 98,673 orders → duplicate reviews exist. Keep the **latest** review per order by `review_answer_timestamp` (551 removed), then 99.2% of orders have a review.
- `products` + `product_category_name_translation` → English category; `sellers` → seller state.

**Aggregations before joining:** payments summed, items rolled up (n items, n sellers, price total, freight total, earliest shipping deadline, dominant category by price, dominant seller by price). If you join raw items + raw payments + raw reviews in one query you'll blow up the row count (fan-out) — that's the classic trap in this dataset. Say that in an interview.

## 4. Cleaning and data-quality decisions

- **8 delivered orders have no delivery timestamp** → can't classify → excluded from delivery metrics (96,478 status-delivered → 96,470 with both delivery & promised timestamps).
- **23 negative transit times** (delivered before carrier scan) — timestamp noise; kept in averages only, negligible.
- **775 orders have no item rows** (mostly canceled before fulfilment) and **1 order has no payment row**. Kept in order counts; delivery metrics use delivered orders.
- **775 orders with missing items** also include some delivered; categories only defined for orders with items.
- **Reviews deduped** as above.
- **Late definition:** delivered **calendar date** > promised date. Because promised dates are dates at midnight, comparing the full timestamp would call an order delivered at 10am on the promised day "late". Calendar-day comparison is the customer's view. **This is a great detail to volunteer.**
- **"On time" is not "just in time":** Olist pads estimates (avg promised 24.4 days vs 12.6 actual). On-time orders arrive on average **13.5 days early**, which is why the late rate is only 6.8% despite some 34-day deliveries.

## 5. Headline findings — say them as sentences

| Finding | Number | One-line meaning |
|---|---|---|
| Late rate | **6.77%** (6,534 / 96,470) | Delivery promise mostly holds, but breaches are costly |
| Late vs on-time delivery time | **34.0 vs 11.0 days**; late orders average **10.6 days late** | Late orders are a different population, not just a day behind |
| Review impact | **2.27 vs 4.29 stars**; 1-star **52.5% vs 6.6%** | Lateness is the biggest review driver in the data |
| Share of 1-star reviews from late orders | **36.7%** while only **6.8%** of orders | Massive concentration — fix delivery to fix reviews |
| Lateness buckets | 1–3d: **3.29** / 24.9% 1-star; 4–7d: **2.10**; 8–14d: **1.67**; 15+d: **1.72** | The damage is front-loaded: even 1–3 days late hurts |
| Handoff effect | **20.8% late** if handoff missed deadline vs **5.4%** on time; **27.8%** of late orders had a late handoff | Seller handoff is a strong early-warning lever |
| Stage decomposition | Late orders: handoff **5.6 vs 2.6 days**, transit **27.9 vs 8.0 days** | Carrier transit is the bigger absolute gap |
| Trend | Peak **19.0% late in Mar 2018** → **1.2% in Jun 2018** | The operation is fixable — a strong positive story |
| Worst states (≥300 orders) | **AL 21.4%**, MA 17.4%, SE 15.2%; **RJ 12.1%** on 12,350 orders; SP 4.5% on 40,494 | North/Northeast problem + RJ volume exposure |
| Categories | **Audio 11.9%** (≥300 orders), **baby 8.1%** (≥500); **office furniture** lowest review **3.65** | Bulky goods and a few categories stand out |
| Repeat purchase | **2.75% vs 2.39%** (180-day), gap **0.36 pp**; overall 2.7% | Honest small effect — don't overclaim churn |

## 6. The two analyses interviewers will dig into

### 6a. Handoff vs transit decomposition
Each delivered order has a chain: purchase → payment approval → carrier pickup → customer delivery.
- **Approval days** = approved_at − purchase (avg ~0.4 days)
- **Handoff days** = carrier pickup − approval (avg 2.6 on-time vs 5.6 late)
- **Transit days** = customer delivery − carrier pickup (avg 8.0 on-time vs 27.9 late)
- **Late handoff** = carrier pickup later than the seller's `shipping_limit_date` (earliest item deadline).

Result: late handoffs are 9.0% of orders but raise the late-delivery risk from 5.4% to 20.8% (~3.9×) and account for 27.8% of late orders. **What to say:** "Both stages contribute. Late handoffs are a controllable early trigger; transit is where the largest absolute delay accumulates — likely carrier routes and distance to North/Northeast states. I'd investigate both, but the handoff miss is the metric I'd put on a daily ops alert."

### 6b. Repeat purchase (180-day)
Design:
1. Sort delivered orders per `customer_unique_id` by purchase time.
2. Take each customer's **first delivered order**.
3. Check whether another delivered order occurs within **180 days after** that purchase.
4. Restrict to first orders purchased on/before **31 Mar 2018** so every customer has a full window (62,297 mature customers).
5. Compare on-time vs late first orders.

Result: on-time 2.75%, late 2.39% → 0.36 pp gap; first-order review 4.26 vs 2.15. **Interpretation:** late delivery clearly wrecks the review; the repeat-purchase penalty is small and imprecise because repurchase is rare (2.7%). Don't say "late delivery causes churn" — say "we see a small association; the review effect is much stronger and more credible."

**Likely curveball:** *"Couldn't you just regress repeat on lateness?"* — You could, but with a 2.7% base rate you'd need a large sample and to control for customer state, category, order value and seller. The comparison is descriptive; a proper model is the next step.

## 7. Seller scorecard logic

- Seller metrics are computed on orders where that seller is the **dominant seller** (largest price share) — simpler than item-level allocation and matches the dashboard's "one order, one seller" view (most orders have one seller anyway).
- Rank **only sellers with ≥30 delivered orders**; annotate top offenders among ≥50 orders; slider allows 10–200.
- Two axes: **late handoff rate** (leading, controllable) and **late delivery rate** (lagging, customer-facing). Bubble size = order volume, colour = late rate.
- Example: `54965b…` — 73 orders, 30.1% late, 53% late handoffs, avg review 3.14; `4a3ca9…` — 1,725 orders, 9.9% late, 8.8% late handoffs, avg review 3.89. **Say:** "Volume matters. The biggest seller has 1,802 orders at 5.3% late — that's 95 late orders, more absolute pain than a small seller at 33%."

## 8. Dashboard

Six pages: **Overview** (KPIs + monthly dual-axis), **Delivery & SLA** (handoff effect, stage decomposition, lateness buckets, monthly table), **Experience Impact** (review by lateness, repeat purchase), **Geography & Categories** (two tabs with filters and scorecards), **Seller Scorecard** (filters, bubble scatter, exportable watchlist), **Methodology**. 

Design choices: same navy/teal/coral system as Project 01; `R$` currency labels; every page leads with "so what"; filters update KPIs and download buttons export exactly what's on screen.

## 9. What I'd improve

- Bring **order margin** and cost-to-serve into GMV to quantify the value of a late delivery.
- **Causal test:** holdout/switchback for handoff alerts or carrier changes; measure late rate and review as outcomes.
- **Promised-date buffer review:** compare late rates by buffer size (`estimate_days`) to see whether some estimates are set too tight.
- **Model:** predict late delivery at checkout using seller, state, category and buffer; route high-risk orders to a proactive notification.
- **Automate refresh and monitoring** for data quality and drift.

## 10. Glossary you must know cold

- **SLA / promised date** — the delivery date shown to the customer at checkout.
- **Handoff / shipping limit date** — the deadline for the seller to hand the parcel to the carrier.
- **Carrier transit** — time from carrier pickup to customer delivery.
- **GMV** — gross merchandise value (sum of order payments here).
- **AOV** — average order value.
- **Cohort** — a group sharing a start event (here, customers split by first-delivery experience).
- **Observational vs causal** — association in historical data vs effect of an intervention; causal claims need randomisation or strong quasi-experimental design.
- **Fan-out** — accidental row multiplication when joining one-to-many tables; avoid by aggregating first.
- **Calendar-date comparison** — comparing dates normalised to midnight, not full timestamps.
