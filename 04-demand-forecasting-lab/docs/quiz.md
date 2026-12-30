# Quiz — Project 04

Answer from memory first, then check. Target: 9/10.

**1.** How many store-days and stores are in train, and how many in test? How many rows are actually modelled, and why?
**2.** Name three cleaning steps in the ETL.
**3.** Why are there no sales lags? What does the model use instead?
**4.** List the main store-profile features and explain how leakage is avoided in the backtest.
**5.** Describe the rolling-origin validation design: how many folds, what windows, and how early stopping is done without peeking.
**6.** Why train on log1p(Sales)?
**7.** What are the backtest results for Naive, Ridge and LightGBM? What do RMSPE and WMAPE measure?
**8.** What drives the forecast (top features)? What does the +1.87% bias in Fold 3 tell you?
**9.** Explain the (R, S) inventory policy and its formulas for safety stock and order-up-to level.
**10.** What are the default inventory results, and why is lead time a bigger lever than service level?

---

## Answers

1. Train **1,017,209 store-days**, **1,115 stores** (1 Jan 2013 – 31 Jul 2015); test **41,088 store-days**, **856 stores** (1 Aug – 17 Sep 2015). Modelled: **844,338** open store-days with Sales > 0. 172,817 closed days are forecast as 0; 54 open days had zero sales and are excluded from training.
2. (a) `StateHoliday` mixed types (`'0'`, 0, `'0.0'`, `'a'`, `'b'`, `'c'`) → normalised `'0'/'a'/'b'/'c'`. (b) Missing store metadata kept missing (competitor distance 3, competitor open date 354, Promo2 start 544) with a `HasCompetitionInfo` flag. (c) League/competition/promo2 derived features (months since competitor, Promo2 tenure, active Promo2 month) computed from dates; Sunday-closure/small-sample awareness. (Also: zero-sales open days excluded, store profile from history only.)
3. The forecast horizon is six weeks (test = 48 days), so `Sales(t−1)` does not exist at prediction time. Instead the model uses calendar (DOW, day, month, week, day-of-year, month/quarter boundaries), promo and holiday flags, store metadata (type, assortment, competitor distance/tenure, Promo2), and a **store profile from past sales** (mean/median log sales, volatility, customers, sales per customer, promo uplift, recent 90-day trend, DOW ratios).
4. Store profile = `STORE_LOG_SALES_MEAN`, `STORE_LOG_SALES_STD`, `STORE_SALES_MEDIAN`, `STORE_CUSTOMERS_MEAN`, `STORE_SALES_PER_CUSTOMER`, `STORE_PROMO_UPLIFT`, `STORE_RECENT_LOG_DIFF`, `STORE_OPEN_RATIO`, `STORE_DOW1..7_LOGDIFF`. Leakage is avoided because `add_store_profile(df, history)` computes them from the history **before each validation window**, never from the window itself; early stopping uses an inner window inside the training history.
5. Three folds of 42 days: Fold 1 28 Mar – 8 May 2015, Fold 2 9 May – 19 Jun 2015, Fold 3 20 Jun – 31 Jul 2015. For each: history = everything before the window; inner 6-week window inside history for early stopping (max 3,000 trees, patience 100); refit on all pre-window history with `round(best_iter × 1.1)` trees; predict the 42-day window. Final model: early stop on 20 Jun – 31 Jul (best 1,853 → 2,038 trees), refit on 844,338 rows, forecast test.
6. RMSPE cares about relative errors; L2 loss on log1p(Sales) behaves like squared percentage error, stabilises variance, and handles multiplicative seasonality. Predictions are expm1-transformed and clipped at 0. (Raw-sales L2 would be dominated by the largest stores.)
7. Naive: 0.2449 / 0.2039 / 0.2240 → mean **0.2243** (WMAPE 0.1822). Ridge: 0.2304 / 0.2148 / 0.2271 → mean **0.2241** (WMAPE 0.1462). LightGBM: 0.1451 / 0.1239 / 0.1224 → mean **0.1305 ± 0.0104** (WMAPE 0.0943). Fold 3: WMAPE 8.38%, MAE 584.5, bias +1.87%; test-store subset 0.1233. **RMSPE** = sqrt(mean(((pred − actual)/actual)²)) on open days with sales > 0; **WMAPE** = Σ|err|/Σactual.
8. Store mean log sales 43.3%, Promo 16.6%, store median sales 16.1%, DayOfWeek 6.2%, DayOfYear 3.1%, store Saturday ratio 2.7%, Day 2.5% (store level ≈ 59% with mean + median). The +1.87% bias means the model over-forecasts on average in Fold 3 — it hasn't fully captured the July summer slide.
9. Periodic review, order-up-to: every R days (default 7), order `qty = max(0, S − inventory position)` where position = on-hand + in-transit. `SS = z × σ × sqrt(R + L)`, `S = Σ forecast over the next (R + L) days + SS`. z = Φ⁻¹(service level); σ = store's backtest RMSE shrunk toward global RMSE (10-observation prior); orders arrive after L days (default 7). Demand on open days is met from stock or lost; holding cost = 0.05%/day of inventory value; stockout cost = 25% margin × lost sales.
10. At 95% service: fill rate **99.83%**, stockout days **0.48%**, average inventory **36,480** per store (5.3 days of supply), holding **0.30%** + lost margin **0.04%** = **0.35%** of demand, net contribution 24.65%. Service level is cheap because the store-level forecast is accurate relative to demand: 80% → 99.5% target moves holding 0.28% → 0.33% and stockout days 1.15% → 0.12%. **Lead time** changes inventory directly: at 95% service, 2 days → 4.06 inventory days (total cost 0.25%), 14 days → 7.17 days (0.48%). Longer lead time lengthens the exposure window that the order-up-to level must cover, so more stock is needed.

## Score yourself
- 9–10: interview-ready.
- 7–8: reread teach pack sections 5–8 and retake.
- ≤6: redo the quiz after reading the teach pack and running the pipeline once.
