# Demo Script — Project 04 (5 minutes)

> Practise out loud twice. Every sentence is short enough to say without notes.

## 0. Setup
```bash
cd 04-demand-forecasting-lab
streamlit run dashboard/app.py
```

## 1. Overview (50 seconds)

"This is my demand forecasting and inventory project, built on Rossmann — 1,115 drugstores, over a million store-days of daily sales from 2013 to mid-2015.

Two questions: how much will each store sell over the next six weeks, and how much stock should sit behind that forecast?

The constraints matter: the forecast horizon is seven weeks, so I can't use yesterday's sales — no lags. The model uses only the calendar, promo and holiday flags, store metadata, and a store profile built from past sales.

I validated with three rolling six-week backtests — train only on the past, predict the future. LightGBM gets **13.0% RMSPE** across folds and **12.2%** on the most recent window — **42% better than the naive baseline** and 42% better than Ridge."

## 2. Demand & Seasonality (40 seconds)

"Before the model, the patterns: **promo days sell 39% more**, mid-December peak days run **52% above** the rest of the year (the December month averages about 26% above), Monday is the strongest day and Saturday the weakest.

The model learns these directly — store level is about 60% of feature importance, then promo, day of week and season."

*Switch to Model & Backtest.* "Here's the fold table — 14.5%, 12.4%, 12.2% — and the feature importance."

## 3. Model & Backtest (50 seconds)

"Each fold is a 42-day window, trained only on data before it. Early stopping is done on an inner six-week window inside the training history — never on the evaluation window.

The final model refits on all 844,000 open store-days with **2,038 trees** and forecasts the 48-day test period for 856 stores.

One honest detail: the last fold has a **+1.9% bias** — it over-forecasts slightly as sales step down into the July summer dip. That's a known limitation; the recent-trend feature is a first fix."

## 4. Store Forecast (40 seconds)

"Pick any store. Here are 12 weeks of actuals, the backtest forecast for June–July, and the forward forecast for August–September. The cards show the total forecast, expected change versus the last six weeks, and the backtest error for that store. You can download the daily forecast."

## 5. Inventory Simulator (70 seconds)

"This is the part most forecasting portfolios skip — turning the forecast into stock.

The policy: review every week, order up to **forecast over the next review plus lead time, plus safety stock** — z times the forecast error times square-root of review plus lead time.

At a **95% service level** with a 7-day lead time, the simulation over all 1,115 stores gives **99.8% fill rate**, **5.3 days of inventory**, and total cost — holding plus lost margin — of **0.35% of demand**.

Now watch the surprise. Raise service level to 99.5%: fill goes to 99.96%, but holding cost moves only from 0.30% to 0.33% of demand. **Service level is cheap** at store level because the forecast is good.

What really moves inventory is **lead time**. At the same service level, a 2-day lead time needs **4.1 days** of stock; 14 days needs **7.2 days**. That's the lever to negotiate with suppliers."

## 6. Close (20 seconds)

"So the deliverables are: a leakage-safe feature pipeline, an honestly validated 12%-RMSPE forecast, a store-level explorer with download, and a live inventory simulator that turned the expected story on its head.

Next: add leading indicators like weather and local events, fix the July drift with better trend features, and move to probabilistic forecasts for safety stock."

## If you only have 2 minutes
Overview → RMSPE 13.0% vs 22.4% naive → backtest design (three rolling windows) → simulator: 99.8% fill, 5.3 days, 0.35% cost → "lead time 2 vs 14 days: 4.1 vs 7.2 days of stock".

## Likely interruptions and one-line answers
- **"Why no lags?"** → "Seven-week horizon — yesterday's sales don't exist yet; I use calendar, promo, store metadata and a history profile."
- **"What's RMSPE?"** → "Root mean squared percentage error on open days with sales > 0; 13.0% means a typical error around 12–13% of sales, with large misses penalised more."
- **"Is the forecast good?"** → "12.2% on the most recent 6-week window, 42% better than a store-mean baseline; top Kaggle entries are ~10–11%."
- **"Why is fill rate 99.8% at 95% service?"** → "Cycle service level is per 14-day cycle; fill rate is per unit sold. Demand over 14 days has small relative uncertainty, so the unit fill rate is higher."
- **"Biggest limitation?"** → "Store-level, total-sales only — no SKU, weather, shelf life or supplier constraints; and the model slightly over-forecasts July."
