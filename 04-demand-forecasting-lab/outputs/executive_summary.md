# Executive Summary — Demand Forecasting & Inventory Simulator

**Prepared for:** Head of Supply Chain / Store Operations
**Data:** Rossmann Store Sales — 1,017,209 store-days, 1,115 stores, 1 Jan 2013 – 31 Jul 2015; forecast horizon 1 Aug – 17 Sep 2015 (48 days, 856 stores requested).

---

## Situation
Store operations needs two things every week: a reliable sales forecast for each store six weeks ahead, and a stocking rule that turns that forecast into an inventory plan. Too little stock loses sales; too much ties up cash. Both the forecast and the stocking rule have to be tested the way they will be used — forecasting the future from the past, never the reverse.

## What the data says

| Question | Answer | Evidence |
|---|---|---|
| How accurate is the forecast? | **RMSPE 13.05% ± 1.04 pp** across three rolling 6-week backtests | LightGBM vs 22.43% naive baseline and 22.41% Ridge — **42% lower error** |
| How good is the most recent window? | **12.24% RMSPE** (20 Jun – 31 Jul 2015, all 1,115 stores) · **12.33%** on the 856 stores in the test set | WMAPE 8.38%, MAE 584.5, bias +1.87% |
| What drives demand? | **Promo +38.8%**, mid-December peak days **+52%** (December month ~+26%), Monday strongest, Saturday weakest | Store level (mean + median) ~59% of gain, promo 17%, day-of-week and day-of-year |
| How much stock is enough? | At **95% service level**, fill rate **99.83%**, **5.3 days** of inventory, total holding + stockout cost **0.35%** of demand | (R, S) policy simulated on the Jun–Jul backtest, all stores |
| Does a higher service level cost much? | **Not at store level:** 80% → 99.5% target moves holding cost 0.28% → 0.33% of demand while stockout days fall 1.15% → 0.12% | Service-level curve |
| What is the real inventory lever? | **Lead time:** 2 days → 4.1 days of stock; 14 days → 7.2 days (total cost 0.25% → 0.48% of demand) | Lead-time sweep |

## Recommended actions
1. **Use the forecast as the baseline for store replenishment.** At a 95% service target it delivers 99.8% fill with 5.3 days of supply; the model needs no sales lags, so it runs at any forecast horizon up to several weeks.
2. **Do not over-engineer safety stock at store level — negotiate lead time instead.** Cutting supplier lead time from 14 to 2 days reduces required inventory by ~43% (7.2 → 4.1 days) at the same service level. That is worth more than squeezing the service target.
3. **Treat promo weeks and December separately.** Promo adds ~39% and mid-December peak days (15–24 Dec) add ~52% (the December month averages ~26% above other months) to demand; the forecast already handles both directly from the calendar, but operations should stress-test capacity and replenishment for those weeks.
4. **Watch the summer drift.** The last fold over-forecasts by +1.87% as sales step down into July — the store recent-trend feature is a first fix; add leading indicators (weather, local events, marketing calendar) and re-forecast weekly.
5. **Pilot before scaling.** Use a store holdout or champion/challenger to measure stockouts, holding cost and sales against the current process.

## Caveats
- Public 2013–2015 data: promo mechanics and store estate have changed. Treat results as a method demonstration, not current benchmarks.
- Inventory is simulated in sales-value units with assumed holding cost (0.05%/day) and 25% margin; no minimum order quantities, shelf-life, capacity or supplier reliability.
- The Kaggle test covers 856 of 1,115 stores; the backtest covers all 1,115 and reports both.
- Forecast uncertainty is taken from the backtest; if future conditions differ, the safety stock will be mis-sized.
