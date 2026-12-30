# Teach Pack 04 · Demand Forecasting & Inventory Simulator

> Read once end-to-end (~35 min), then give the demo script out loud twice. Everything you need to defend this project is here.

## 1. The 60-second story

> "Rossmann is a German drugstore chain — 1,115 stores, over a million store-days of daily sales from 2013 to mid-2015. The business question is simple: how much will each store sell over the next six weeks, and how much stock should sit behind that forecast? I built 36 features that are all known in advance — calendar, promo, holidays, store metadata and each store's history profile — because a seven-week-ahead forecast can't use yesterday's sales. I validated with three rolling-origin backtests, each a six-week window, training only on data before the window and using an inner window for early stopping so the evaluation window is never touched. LightGBM on log sales got RMSPE 13.05% across folds and 12.24% on the most recent window, 42% better than the naive baseline. Then I turned the forecast into a periodic-review inventory policy and simulated it on the backtest with real demand: at a 95% service level it fills 99.83% of demand with 5.3 days of inventory at a total cost of 0.35% of demand. The surprising finding: service level is cheap at store level — lead time is the real inventory driver, going from 4.1 days of stock at a 2-day lead time to 7.2 days at 14 days."

## 2. Business logic — why this project exists

Forecasting and inventory are two halves of one decision:
1. **Forecast** — how much will each store sell? (RMSPE, WMAPE, bias.)
2. **Stock** — how much inventory is needed so demand is met without tying up cash? (fill rate, inventory days, holding cost vs lost margin.)

Every design choice serves one of these:
- **No sales lags** → the forecast works at a multi-week horizon.
- **Rolling-origin validation** → the score reflects how the model will be used.
- **Store profile features** → the model knows each store's level and weekly shape without a lag.
- **Inventory simulation on the backtest** → the forecast is stress-tested in the decision it drives.

## 3. The data — tables and grain

| Table | Rows | Grain | Used for |
|---|---:|---|---|
| `train.csv` | 1,017,209 | one store × one calendar day | `Sales`, `Customers`, `Open`, `Promo`, `StateHoliday`, `SchoolHoliday`, target history |
| `test.csv` | 41,088 | one store × one day, 1 Aug – 17 Sep 2015 (48 days) | forecast horizon — **856 stores only** |
| `store.csv` | 1,115 | one store | `StoreType`, `Assortment`, competitor distance and open date, `Promo2` programme and start week |

- **Open days:** 844,392 of 1,017,209 (83.0%). 172,817 closed days (Sundays, public holidays) — forecast as 0 and excluded from modelling. 54 open days had zero sales.
- **Modelled rows:** 844,338 open store-days with Sales > 0. All 1,115 stores.
- **Zero sales overall:** 17.0% of train rows; this is mostly closed days, not open days with no demand.
- **Stores in test:** 856 of 1,115 — Kaggle asks forecasts only for those. Validation covers all 1,115 and I also report the 856-store subset.
- **Only 33 of 1,115 stores ever open on Sunday** — never compare Sunday averages naively.

## 4. ETL and feature engineering

`etl.py` does:
- `StateHoliday` arrives with mixed types (`'0'`, `0`, `'0.0'`, `'a'`, `'b'`, `'c'`) → normalised to `'0'` / `'a'` / `'b'` / `'c'`.
- Store metadata merged on `Store`; missing values kept missing for LightGBM (3 stores have no competitor distance; 354 no competitor open date; 544 no Promo2 start).
- Calendar: `DayOfWeek`, `Day`, `Month`, `Year`, `WeekOfYear` (ISO), `DayOfYear`, month-start/end, quarter-end.
- Competition: `CompetitionOpenMonths` = months since the competitor opened (clipped at 0 once open; NaN if unknown) and a `HasCompetitionInfo` flag.
- Promo2: `Promo2OpenMonths` (since the ISO start week), `Promo2Running`, `IsPromo2Month` (the month abbreviation is in the store's `PromoInterval` and the date is after Promo2 started).

`features.py` builds the **store profile** from history only (open days with Sales > 0), via `add_store_profile(df, history)`:
- `STORE_LOG_SALES_MEAN` — mean of log1p(Sales): geometric-mean store size.
- `STORE_LOG_SALES_STD` — volatility of log sales.
- `STORE_SALES_MEDIAN` — median sales.
- `STORE_CUSTOMERS_MEAN` — mean customers per open day.
- `STORE_SALES_PER_CUSTOMER` — Σ sales ÷ Σ customers.
- `STORE_PROMO_UPLIFT` — mean log sales on promo days minus non-promo days (store-specific promo response).
- `STORE_RECENT_LOG_DIFF` — last 90 days mean log sales minus the store's overall mean (growth/decline trend).
- `STORE_OPEN_RATIO` — open days ÷ calendar span.
- `STORE_DOW1..7_LOGDIFF` — store's day-of-week log deviation from its own mean (weekly shape).

**Why these and not sales lags?** At a 7-week horizon, `Sales(t−1)` does not exist yet. An honest model uses only what is known at forecast time: the calendar (including future promos), store metadata and a summary of past sales. If I had used lags, validation would look great and production would fail.

**Why no `Store` ID as a feature?** Tested and it did not improve RMSPE (0.1186 with vs 0.1176 without in a quick check; final honest backtest without Store ID = 0.1224 on fold 3). The store profile already captures the store level, and leaving the ID out makes the model usable for a new store with some history.

## 5. Validation design — the core of the project

**Rolling-origin backtest.** Three folds of 42 days (6 weeks), stepping back from the end of the training period:

| Fold | Window | What precedes it |
|---|---|---|
| 1 | 28 Mar – 8 May 2015 | ~27 months of history |
| 2 | 9 May – 19 Jun 2015 | ~28 months |
| 3 | 20 Jun – 31 Jul 2015 | ~29 months (most similar to the Aug–Sep test period) |

For each fold:
1. **History** = all data before `valid_start`. The store profile for the fold is computed from that history only.
2. **Inner early stopping:** take the last 6 weeks inside the history as an inner validation window; train on data before it; early-stop on the inner window → `best_iter`.
3. **Refit** on all history before the fold window with `n = round(best_iter × 1.1)` trees.
4. **Predict** the fold window (42 days ahead) for every store-day; closed days forecast 0.

This is the honest version of "train on the past, predict the future". The outer evaluation window never influences early stopping or the store profile. The final model repeats the same recipe using 20 Jun – 31 Jul 2015 as the inner window (best_iter 1,853 → 2,038 trees) and refits on 100% of train before forecasting the test set.

**Metric:** RMSPE on open days with actual Sales > 0 (the Kaggle Rossmann metric):
`RMSPE = sqrt(mean(((forecast − actual) / actual)²))`.
Also WMAPE = Σ|err| / Σactual, MAE, bias = mean((forecast − actual)/actual). RMSPE punishes large percentage misses, especially on small stores; WMAPE is a size-weighted sanity check.

**Results (backtest, RMSPE):**

| Model | Fold 1 | Fold 2 | Fold 3 | Mean ± std | WMAPE mean |
|---|---:|---:|---:|---:|---:|
| Naive (store mean × DOW) | 0.2449 | 0.2039 | 0.2240 | 0.2243 | 0.1822 |
| Ridge regression (log target) | 0.2304 | 0.2148 | 0.2271 | 0.2241 | 0.1462 |
| **LightGBM (log target)** | **0.1451** | **0.1239** | **0.1224** | **0.1305 ± 0.0104** | **0.0943** |

- **LightGBM beats naive by 42% and Ridge by 42%.**
- Fold 3 detail: WMAPE 8.38%, MAE 584.5, bias **+1.87%** (slight over-forecast into the July summer dip). On the 856 test stores: 0.1233.
- Fold 1 is hardest (0.1451): less history, spring demand shift.
- **Why is Ridge barely better than naive?** A linear model on log sales with expm1 back-transform is biased low (Jensen's inequality) and cannot capture the store × promo × season interactions; its RMSPE is driven by small stores. Its WMAPE (0.146) is better than naive (0.182) — that is the size-weighting difference between the two metrics.

## 6. Models

- **Naive baseline:** `exp(store mean log sales + store DOW log deviation)` — a store's typical level adjusted only for day of week. No promo, no seasonality.
- **Ridge:** same features as LightGBM (median imputation, standardisation, one-hot categoricals), log target. Reference for "how much does nonlinearity buy?"
- **LightGBM (selected):** gradient boosting on `log1p(Sales)`; L2 loss on log sales ≈ minimising relative errors and handles multiplicative seasonality; predictions `expm1` then clipped at 0. Parameters: `learning_rate=0.05`, `num_leaves=63`, `min_child_samples=40`, `subsample=0.9` with `subsample_freq=1`, `colsample_bytree=0.8`, `reg_alpha=0.1`, `reg_lambda=1.0`, max 3,000 trees with early stopping (100 rounds).
- **Why log target?** RMSPE cares about percentage error, not absolute units; log-space training matches that and stabilises variance (a 10% miss on a 3,000 store matters as much as on a 20,000 store).

## 7. Error analysis and feature importance

- **Demand patterns (full data, open days with sales > 0):** promo days average **8,229 vs 5,930** (+38.8%). Mid-December days (15–24 Dec) average **10,414 vs 6,851** (+52%); the whole December month averages ~26% above other months. Monday is the strongest day (8,216), Saturday the weakest (5,875). Only 33 of 1,115 stores ever open on Sunday.
- **Feature importance (gain, final model):** `STORE_LOG_SALES_MEAN` 43.3% · `Promo` 16.6% · `STORE_SALES_MEDIAN` 16.1% · `DayOfWeek` 6.2% · `DayOfYear` 3.1% · `STORE_DOW6_LOGDIFF` 2.7% · `Day` 2.5% · `STORE_PROMO_UPLIFT` 1.3% · `WeekOfYear` 1.3% · `STORE_DOW2_LOGDIFF` 1.1%. Store level (mean + median) carries ~59% of gain; promo and calendar carry most of the rest.
- **Error by dimension (fold 3, from `error_by_dimension.csv`):** RMSPE is highest on Sundays (16.65%, but only 193 open store-days) and Saturdays (15.66%); **promo days are actually slightly easier** (11.64% vs 12.64% on non-promo days) because the promo effect is large and predictable; store types a (12.67%) and c (12.53%) carry the most error, while small-sample type b (17 stores) is lowest at 10.1%; July (12.64%) is harder than June (10.96%).
- **Bias +1.87% in fold 3** — the model over-forecasts slightly as sales step down through July; bias is positive on weekdays (up to +5.8% on Saturdays) and negative on Sundays (−5.3%). Recent-trend features help but a stronger seasonality or leading-indicator model is the next step.

## 8. Inventory simulator — the math and the surprise

**Policy:** periodic review, order-up-to (R, S):
- Review every **R** days (default 7), staggered across stores by `Store % R`; an order placed at the end of day t arrives at the start of day **t + L** (lead time L, default 7 days).
- **Safety stock:** `SS = z × σ × sqrt(R + L)`, where `z = Φ⁻¹(service level)` and `σ` is the store's forecast-error RMSE (backtest residuals), shrunk toward the global RMSE with a 10-observation prior.
- **Order-up-to level:** `S = Σ forecast over the next (R + L) days + SS`; order `qty = max(0, S − inventory position)` where position = on-hand + in-transit.
- **Demand** is the actual sales on open days (0 on closed days). Unmet demand is lost. Inventory is carried across closed days.
- **Costs:** holding = `holding_rate_daily × end-of-day inventory value` (default 0.05%/day ≈ 18%/yr); stockout cost = `margin × lost sales` (margin 25%). Net contribution = margin × fulfilled sales − holding cost.
- **Start state:** on-hand = forecast over the first R + L days + SS (steady state). Simulation runs over the 42-day fold-3 window for all 1,115 stores.

**Defaults result (95% service, 7d lead, weekly review, 0.05%/day, 25% margin):**

| Metric | Value |
|---|---:|
| Fill rate achieved | **99.83%** |
| Stockout days | **0.48%** |
| Average inventory per store | **36,480** |
| Inventory days of supply | **5.30** |
| Holding cost (% of demand) | **0.30%** |
| Lost margin (% of demand) | **0.04%** |
| Total cost (% of demand) | **0.35%** |
| Net contribution (% of demand) | **24.65%** |

**Service-level curve:**

| Target | Fill rate achieved | Stockout days | Inventory days | Holding % demand | Lost margin % demand | Total cost % demand |
|---|---:|---:|---:|---:|---:|---:|
| 80% | 99.55% | 1.15% | 4.96 | 0.28% | 0.11% | 0.40% |
| 90% | 99.73% | 0.71% | 5.14 | 0.30% | 0.07% | 0.36% |
| 95% | 99.83% | 0.48% | 5.30 | 0.30% | 0.04% | 0.35% |
| 99% | 99.94% | 0.20% | 5.60 | 0.32% | 0.02% | 0.34% |
| 99.5% | 99.96% | 0.12% | 5.71 | 0.33% | 0.01% | 0.34% |

**The finding:** because the forecast is accurate at store level (12% RMSPE on a daily number ~6,000), a 2-week demand cycle has small relative uncertainty; safety stock is cheap. Raising the target from 80% to 99.5% costs ~0.05 pp of demand in holding and removes almost all stockouts. **Service level is not where the money is — lead time is:**

| Lead time (95% service) | 2 days | 7 days | 14 days |
|---|---:|---:|---:|
| Fill rate achieved | 99.93% | 99.83% | 99.74% |
| Inventory days of supply | 4.06 | 5.30 | 7.17 |
| Total cost (% of demand) | 0.25% | 0.35% | 0.48% |

Delaying the review period or lengthening the lead time forces more stock (you cover a longer exposure window) and raises holding cost. That is the conversation to have with suppliers.

**Say this in the interview:** *"I expected the classic 'last points of service cost the most' story — it didn't happen at store level because the forecast is good relative to store-level demand. Reporting what the simulation actually showed — that lead time dominates — is the interesting part."*

## 9. Dashboard

6 pages:
1. **Overview** — headline KPIs, 2.5-year demand chart with backtest/forecast windows, three "what this proves" cards.
2. **Demand & Seasonality** — day-of-week × promo, monthly seasonality, holiday effects, store leaderboard by store type.
3. **Model & Backtest** — model comparison, fold table, daily actual vs forecast, per-store backtest, error by dimension, feature importance.
4. **Store Forecast** — pick any of the 856 forecast stores: 12 weeks of actuals + backtest + forward forecast, KPI cards, daily table, CSV download, extremes.
5. **Inventory Simulator** — live sliders (service level, lead time, review period, holding cost, margin) recompute the simulation across 1,115 stores with a service-level curve, lead-time sweep, trade-off tables and store-level results.
6. **Methodology** — data, features, validation, metrics, formulas, limitations, reproduce.

## 10. What I'd improve / next steps

- **Add sales lags for short horizons** (e.g., a 1–7 day forecast can use recent sales and a separate model), and blend with a long-horizon model like this one.
- **External signals:** weather, local events, school calendars, marketing campaigns, public holidays by state.
- **Better trend handling:** recent slope / exponentially weighted store level, or a "month-of-year × store" interaction, to fix the July bias.
- **Probabilistic forecasts:** quantile LightGBM (P10 / P50 / P90) to size safety stock per store instead of one global service level.
- **SKU / category level:** store-level sales hide product mix; the real inventory problem lives at SKU level with lead time and shelf life per SKU.
- **Richer inventory model:** minimum order quantities, capacity, back-orders, supplier reliability, quantity discounts, and a stockout goodwill penalty.
- **Deployment:** weekly retrain, drift monitoring (PSI, RMSPE on rolling windows), automated alerts.

## 11. Glossary you must know cold

- **RMSPE** — root mean squared percentage error: sqrt(mean(((forecast − actual)/actual)²)); the Kaggle metric; lower is better.
- **WMAPE** — weighted MAPE: Σ|error| ÷ Σactual — a size-weighted percentage error.
- **Bias** — mean((forecast − actual)/actual): positive = over-forecast.
- **Rolling-origin backtest** — multiple train-past / test-future windows stepping forward through time; the only honest way to validate time-series forecasts.
- **Lead time (L)** — days between placing an order and receiving it.
- **Review period (R)** — days between inventory reviews/orders.
- **Order-up-to (R, S) policy** — every R days order enough to raise the inventory position to level S.
- **Safety stock / cycle service level** — buffer against forecast error; z is the normal quantile of the target service level.
- **Fill rate** — share of demand actually met from stock (unit fill) vs **cycle service level** (probability a cycle doesn't stock out). They are different — I report both.
- **Inventory days of supply** — average inventory ÷ average daily demand.
- **Holding cost** — cost of keeping one unit of inventory for a period; here 0.05% of value per day.
- **Lost margin** — gross margin forgone on sales that stock out.
- **Jensen's inequality** — exp(mean of log) ≠ mean of exp; why log-target Ridge under-predicts the mean.
