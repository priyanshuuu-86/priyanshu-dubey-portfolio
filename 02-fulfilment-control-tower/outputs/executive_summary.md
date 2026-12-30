# Executive Summary — Fulfilment & Customer Experience Control Tower

**Prepared for:** Head of Operations / Customer Experience
**Data:** Olist Brazilian marketplace, 99,441 orders (Sep 2016 – Oct 2018); delivery metrics on 96,470 delivered orders; trend window Jan 2017 – Aug 2018.

---

## Situation
Olist promises a delivery date at checkout. Most orders arrive early or on time, but late deliveries generate a hugely disproportionate share of 1-star reviews. Operations needs to know where lateness starts and which states, categories and sellers to fix first.

## What the data says

| Question | Answer | Evidence |
|---|---|---|
| How often are deliveries late? | **6.77%** — 6,534 of 96,470 delivered orders | Delivered calendar date vs promised date |
| How late are late orders? | **34.0 days** end-to-end vs 11.0 on time; **10.6 days** past the promise on average | Delivery timestamp − purchase timestamp |
| What does lateness do to reviews? | **2.27 stars vs 4.29**; 1-star share **52.5% vs 6.6%**; late orders are **6.8% of orders but 36.7% of 1-star reviews** | Reviews on delivered orders |
| How quickly does it hurt? | Even **1–3 days late** → avg **3.29** stars, **24.9%** 1-star | Lateness buckets |
| Is it a seller or carrier problem? | **Both.** Late orders: 27.9 days transit vs 8.0, handoff 5.6 vs 2.6 days. Late handoff → **20.8%** late vs **5.4%** (≈3.9×) and explains **27.8%** of late orders | Handoff vs deadline, stage decomposition |
| Has it improved? | **Yes.** Peak **19.0%** late in Mar 2018 → **1.2%** in Jun 2018 | Monthly trend |
| Where is it worst? | **AL 21.4%**, MA 17.4%, SE 15.2% (≥300 orders). Largest exposure: **RJ 12.1%** across 12,350 orders (R$2.06M GMV) | State scorecard |
| Which categories? | **Audio 11.9%** late (344 orders); **baby 8.1%** among major categories; **office furniture** lowest review **3.65** (20.7-day delivery, 27.5% late handoffs) | Category scorecard |
| Do late customers come back? | **Slightly fewer:** 180-day repeat 2.39% vs 2.75% — a small 0.36 pp gap. Review damage is the clearer effect | First-order cohort, 62,297 mature customers |

## Recommended actions

1. **Treat late handoffs as an early-warning trigger.** 9% of orders are handed over after the seller deadline; they are ~4× more likely to arrive late. Require a reason code and same-day escalation when a seller misses its shipping limit.
2. **Prioritise RJ, BA, CE and the Northeast for carrier-side investigation.** RJ alone has 12,350 orders at 12.1% late. Work with carriers on transit time to these states.
3. **Build a seller watchlist by volume × late rate, not rate alone.** A 10% late rate on 1,700 orders (e.g. seller `4a3ca9…`, 9.9% late, 1,725 orders) matters more than a 30% rate on 70 orders.
4. **Review promised-date buffers for bulky categories.** Office furniture takes 20.7 days on average (avg review 3.65) with 27.5% of orders handed late; longer estimates or a dedicated bulky-goods lane would protect reviews.
5. **Run a holdout test** before scaling any intervention, and bring order margin into the model to value late deliveries properly.

## Caveats
Observational public data (2016–2018); late delivery is not randomly assigned; small-sample noise in seller rankings; repeat-purchase analysis is underpowered; no cost/margin data.
