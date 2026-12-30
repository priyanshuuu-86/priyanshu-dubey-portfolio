# 04 · Demand Forecasting & Inventory Simulator

**Role target:** Data Scientist (portfolio project 4 of 4)
**Stack:** Python (pandas, NumPy), LightGBM, scikit-learn (baseline), Plotly, Streamlit
**Dataset:** [Rossmann Store Sales](https://www.kaggle.com/datasets/pratyushakar/rossmann-store-sales) — 1,017,209 store-days across 1,115 stores (2013-01-01 → 2015-07-31); forecast horizon 41,088 store-days across 856 stores (2015-08-01 → 2015-09-17).
**Live app:** Streamlit Community Cloud (link added after deployment)

---

## The business problem

A retailer has to answer two linked questions every week: **how much will each store sell over the next six weeks, and how much stock should sit behind that forecast?**

1. **Forecast** daily sales per store for a 6-week horizon using only information known in advance — calendar, promotions, holidays, store metadata and each store's history profile. (No sales lags: they don't exist 7 weeks ahead.)
2. **Validate** the way the forecast will be used: three rolling-origin backtests, each trained only on data before its 42-day window, with early stopping on an inner window inside the training history — never on the evaluation window.
3. **Turn the forecast into inventory**: simulate a periodic-review order-up-to policy (review every R days, order up to S = forecast over R + L days + z × σ × √(R+L)) against real demand and price the trade-off between holding stock and losing sales.

## What I built

| Layer | What it does | Output |
|---|---|---|
| **ETL (Python)** | Joins train/test with store metadata; cleans mixed-type `StateHoliday`; derives calendar, competition-tenure and Promo2 features | `train_base.parquet` (1,017,209 × 32), `test_base.parquet` (41,088 × 31), `data_quality.json` |
| **Feature engineering** | 36 features: calendar, promo/holiday flags, store metadata, and a store profile (mean/median sales, volatility, customers, sales per customer, promo log-uplift, last-90-day trend, 7 day-of-week ratios) computed **only from sales before the forecast window** | `src/features.py` |
| **Rolling-origin backtest** | 3 folds × 42 days (28 Mar – 8 May, 9 May – 19 Jun, 20 Jun – 31 Jul 2015); LightGBM on `log1p(Sales)` with inner-window early stopping, refit on all pre-window history | 5-fold-style backtest table, RMSPE by fold |
| **Baselines** | Naive: store geometric-mean sales × store day-of-week ratio. Ridge regression on the same features (log target, one-hot + median imputation) | Model comparison |
| **Final model** | Early-stop on 20 Jun – 31 Jul, refit on 100% of open store-days: **2,038 trees** | `test_forecast.csv` (41,088 rows) |
| **Inventory simulator** | (R, S) periodic review with forecast-error sigma from the backtest; holding cost, lost margin, fill rate, stockout days, inventory days; live service-level and lead-time sliders | `inventory_curve.csv`, `inventory_leadtime.csv`, `inventory_store_default.csv` |
| **Dashboard** | 6 pages: Overview, Demand & Seasonality, Model & Backtest, Store Forecast, Inventory Simulator, Methodology | `dashboard/app.py` |

## Headline results

### Forecast accuracy (open days with Sales > 0, RMSPE — lower is better)

| Model | Fold 1 (Mar–May) | Fold 2 (May–Jun) | Fold 3 (Jun–Jul) | Mean ± std | WMAPE mean |
|---|---:|---:|---:|---:|---:|
| Naive (store mean × day-of-week) | 0.2449 | 0.2039 | 0.2240 | 0.2243 | 0.1822 |
| Ridge regression | 0.2304 | 0.2148 | 0.2271 | 0.2241 | 0.1462 |
| **LightGBM (log target) — selected** | **0.1451** | **0.1239** | **0.1224** | **0.1305 ± 0.0104** | **0.0943** |

- **LightGBM beats the naive baseline by 42%** (RMSPE 13.05% vs 22.43%) and Ridge by 42% on RMSPE.
- **Most recent window (20 Jun – 31 Jul 2015): RMSPE 12.24%** across all 1,115 stores; **12.33%** on the 856 stores that appear in the Kaggle test set. WMAPE 8.38%, MAE 584.5, bias **+1.87%** (slight over-forecast going into the July summer dip).
- **Fold spread is small:** 0.1305 ± 0.0104; the weaker Fold 1 (14.51%) shows a forecast is harder when the model has less history and spring demand turns.
- **Final model:** inner early stop picked 1,853 trees (inner RMSPE 11.74%); refit with 2,038 trees on 844,338 open store-days, then forecast the 48-day test horizon.
- **Forecast horizon:** 35,093 open store-days (85.4% of 41,088); total forecast sales and promo uplift in `outputs/metrics.json`.

### What drives demand

- **Promo days sell +38.8% more** (mean 8,229 vs 5,930) — the single most controllable driver. Promo is 44.6% of open days.
- **December is the peak season:** the month averages ~26% above the rest of the year, and the **peak days (15–24 Dec) run +52%** (mean 10,414 vs 6,851). November is also strong (7,189) while July–September are the summer trough (~6,550–6,950).
- **Day of week:** Monday is the strongest day (8,216), Saturday the weakest (5,875); only 33 of 1,115 stores ever open on Sunday.
- **Where the forecast errs:** RMSPE is highest on weekends (Saturday 15.7%, Sunday 16.7% on only 193 open store-days), on non-promo days (12.6% vs 11.6% on promo days) and for store types a/c (12.7% / 12.5%); bias is positive on weekdays (up to +5.8% on Saturday) and slightly negative on Sundays.

### Feature importance (LightGBM gain, final model)

`STORE_LOG_SALES_MEAN` 43.3% · `Promo` 16.6% · `STORE_SALES_MEDIAN` 16.1% · `DayOfWeek` 6.2% · `DayOfYear` 3.1% · `STORE_DOW6_LOGDIFF` 2.7% · `Day` 2.5% · `STORE_PROMO_UPLIFT` 1.3% · `WeekOfYear` 1.3% · `STORE_DOW2_LOGDIFF` 1.1%.
Store level (mean + median) carries ~59% of gain; promo and the calendar carry most of the rest. Correlated store-level features share credit — that is why both mean and median appear.

### Inventory simulator (validation window, all 1,115 stores, default assumptions)

Defaults: 95% cycle service level, 7-day lead time, weekly review, holding 0.05% of inventory value per day (≈18%/yr), 25% gross margin.

| Metric | Default | 80% service | 99.5% service |
|---|---:|---:|---:|
| Fill rate achieved | **99.83%** | 99.55% | 99.96% |
| Stockout days | **0.48%** | 1.15% | 0.12% |
| Average inventory per store | **36,480** | 34,165 | 39,209 |
| Inventory days of supply | **5.30** | 4.96 | 5.71 |
| Holding cost (% of demand) | **0.30%** | 0.28% | 0.33% |
| Lost margin (% of demand) | **0.04%** | 0.11% | 0.01% |
| **Total cost (% of demand)** | **0.35%** | 0.40% | 0.34% |
| Net contribution (% of demand) | **24.65%** | 24.32% | 24.68% |

**The insight is not "the last points of service cost the most" — at store level the opposite is true.** With a 12%-RMSPE daily forecast, demand over a 2-week cycle is large relative to its uncertainty, so safety stock is cheap: raising the service target from 80% to 99.5% moves holding cost by only ~0.05 pp of demand and cuts stockout days tenfold. **Lead time is the real inventory lever:**

| Lead time (at 95% service) | 2 days | 7 days | 14 days |
|---|---:|---:|---:|
| Inventory days of supply | 4.06 | 5.30 | 7.17 |
| Total cost (% of demand) | 0.25% | 0.35% | 0.48% |
| Fill rate achieved | 99.93% | 99.83% | 99.74% |

Negotiating a shorter lead time (or more frequent supplier deliveries) does more for inventory than squeezing safety stock does. That is the kind of finding a manager can act on — and it only appeared because the simulator ran on a real forecast, not a perfect one.

## Key files

```
04-demand-forecasting-lab/
├── src/
│   ├── config.py          # paths, validation design, LightGBM params, inventory defaults
│   ├── etl.py             # raw CSVs → train_base / test_base parquet + data_quality.json
│   ├── features.py        # store profile (leakage-safe, from history only) + feature lists
│   ├── eda.py             # small committed EDA tables for the dashboard
│   ├── simulate.py        # periodic-review (R, S) inventory simulator + service-level curve
│   └── train.py           # rolling-origin backtest, final model, forecast, inventory, 7 figures, metrics.json
├── dashboard/app.py       # 6-page Streamlit app incl. live store forecast and inventory simulator
├── outputs/
│   ├── metrics.json
│   ├── executive_summary.md
│   ├── figures/           # 7 PNGs
│   └── tables/            # 20 CSVs (forecast, validation, inventory, EDA, backtest)
├── docs/                  # teach pack, interview Q&A, demo script, quiz
├── tests/                 # invariant tests
├── requirements.txt
└── README.md
```

## How to run

```bash
cd 04-demand-forecasting-lab
python -m pip install -r requirements.txt

# Data (not committed): download the Kaggle dataset into data/raw/
#   train.csv, test.csv, store.csv
#   python -c "import kagglehub; print(kagglehub.dataset_download('pratyushakar/rossmann-store-sales'))"

python src/etl.py        # ~2s   → train_base / test_base parquet + data_quality.json
python src/train.py      # ~7 min → backtest, final model, forecast, inventory simulation, figures
streamlit run dashboard/app.py
pytest -q                # invariant tests
```

Raw data and `models/model_lgbm.txt` are **not committed** (root `.gitignore`); the dashboard runs on committed CSV/JSON outputs only.

## Limitations (say these before an interviewer asks)

- **No sales lags and no external signals.** A 7-week horizon cannot use yesterday's sales; the model relies on calendar, promo/holiday flags, store metadata and the store profile. In production I would add leading indicators (weather, local events, marketing calendar) and re-forecast weekly.
- **Public 2013–2015 data.** Promo mechanics and the store estate have changed since; the numbers are a method demonstration, not current benchmarks.
- **Test covers 856 of 1,115 stores.** Forecasts exist only for those 856; the backtest covers all 1,115, so I report both RMSPE numbers.
- **July drift:** Fold 3 over-forecasts by +1.87% as sales step down into the summer trough; the recent-trend feature is a first fix, not a full seasonality model.
- **Inventory is a stylised (R, S) policy** in sales-value units: no minimum order quantities, shelf-life, capacity, back-orders, supplier reliability, goodwill loss or quantity discounts. Holding cost and margin are assumptions.
- **Demand uncertainty is measured from the backtest** (store RMSE shrunk toward the global RMSE), which assumes the future forecast errors look like the past six weeks.

## Source

Rossmann Store Sales dataset (Kaggle, `pratyushakar/rossmann-store-sales` mirror). Raw files are not committed.
