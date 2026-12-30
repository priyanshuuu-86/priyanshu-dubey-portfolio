# Interview Q&A — Project 04 (Demand Forecasting & Inventory Simulator)

> 24 questions, grouped by difficulty. Cover the answer, then say it out loud in your own words.

## A. Framing

**1. Tell me about this project in 60 seconds.**
Rossmann is a German drugstore chain with 1,115 stores and over a million store-days of daily sales. I forecast daily sales per store for six weeks ahead and then turn that forecast into an inventory policy. Because the horizon is seven weeks, I deliberately don't use sales lags — only the calendar, promo and holiday flags, store metadata and a leakage-safe store profile from past sales. I validated with three rolling-origin backtests, each six weeks, training only on data before the window and using an inner window for early stopping. LightGBM on log sales got RMSPE 13.0% across folds and 12.2% on the most recent window — 42% better than a naive store-mean baseline and 42% better than Ridge. I then simulated a periodic-review inventory policy over the backtest: at 95% service level it meets 99.8% of demand with 5.3 days of inventory and total cost 0.35% of demand. The surprise was that service level is cheap at store level; lead time is the real inventory driver.

**2. Why this dataset and why this project?**
It's the classic retail forecasting problem: strongly seasonal, promo-driven, store-level, with a real test horizon. It shows time-series validation, feature engineering without target leakage, and the step most portfolios skip — turning a forecast into a decision (inventory) and measuring the cost trade-off.

**3. What was the hardest part?**
Honest time-series validation. It's easy to leak the future: computing store profiles on all data, early-stopping on the evaluation window, or using recent-sales lags. I built `add_store_profile` so profiles come only from history before each fold, and used an inner 6-week window inside the training history for early stopping. The second hardest part was the inventory simulator — getting the order-up-to logic right (the first version let closed stores never place orders!).

## B. Data & features

**4. Walk me through the data.**
Train is 1,017,209 store-days across 1,115 stores from 1 Jan 2013 to 31 Jul 2015 — Sales, Customers, Open, Promo, StateHoliday, SchoolHoliday. Test is 41,088 store-days for 856 stores from 1 Aug to 17 Sep 2015. Store metadata has store type, assortment, competitor distance/open date and Promo2 details. 83% of train days are open; closed days are forecast as 0; I model 844,338 open days with sales > 0.

**5. What data-quality issues did you handle?**
`StateHoliday` was mixed-type — '0', 0, '0.0', 'a', 'b', 'c' — normalised to four categories. `store.csv` has missing competitor distance (3 stores), competitor-open dates (354) and Promo2 start (544); LightGBM handles missing natively and I add a has-competition flag. 54 open days had zero sales — excluded from training. Only 33 of 1,115 stores ever open on Sunday, so Sunday averages are small-sample.

**6. Why can't you use lag features?**
The forecast horizon is six weeks (test 48 days). `Sales(t−1)` doesn't exist for those future days. You could use recursive lags — predict day 1, feed it back in for day 2 — but errors compound and it's a different model. With only calendar, promo, store metadata and store profile I get 12% RMSPE, so the calendar does most of the work.

**7. Explain the store profile features.**
From history only, per store: mean and median log sales, volatility, mean customers, sales per customer, promo uplift (log difference between promo and non-promo days), a last-90-day vs overall trend difference, open ratio, and seven store-specific day-of-week ratios. They capture the store's size, shape and momentum without lag features. The recent-trend feature (last 90 days) is like a slow-moving lag.

**8. Why log target?**
RMSPE penalises percentage errors equally across store sizes; training on log1p(Sales) makes L2 loss behave like squared percentage error and stabilises variance. I expm1 predictions back and clip at zero. L2 on raw sales would spend its capacity fitting the biggest stores in absolute terms.

## C. Validation & model

**9. How does your rolling-origin backtest work?**
Three folds of 42 days ending 31 Jul 2015: 28 Mar–8 May, 9 May–19 Jun, 20 Jun–31 Jul. For each fold I take history strictly before the window, compute the store profile from that history, take the last six weeks of history as an inner validation window for early stopping, then refit on all history before the window with the chosen number of trees and predict the six-week window. Never the other way around.

**10. Why inner early stopping?**
If I early-stop on the evaluation window, the evaluation is optimistic — I'd be using the future to pick the model. The inner window (inside the training history) mimics the same 6-week horizon but only uses data available at that point.

**11. What are the results?**
Naive baseline 0.2243 RMSPE, Ridge 0.2241, LightGBM 0.1305 ± 0.0104 across folds (Fold 1 0.1451, Fold 2 0.1239, Fold 3 0.1224). Fold 3 WMAPE 8.38%, MAE 584.5, bias +1.87%. On the 856 test stores in fold 3: 0.1233. LightGBM beats naive and Ridge by 42% in RMSPE.

**12. Why is Ridge barely better than the naive baseline?**
On RMSPE, the linear model on log sales is biased low after expm1 (Jensen's inequality) and can't capture interactions; small stores blow up percentage errors. Its WMAPE (0.146) is clearly better than naive (0.182), showing the difference between size-weighted and unweighted percentage error. GBM gets both.

**13. What is RMSPE, and why not RMSE or MAE?**
RMSPE = sqrt(mean(((forecast − actual)/actual)²)) — Kaggle's Rossmann metric; it weights a 10% miss equally for a small and a big store. RMSE would be dominated by the biggest stores; MAE is linear and not comparable across store sizes; WMAPE is a useful size-weighted companion. I report all four.

**14. Which features matter most?**
Gain importance: store mean sales 43.3%, Promo 16.6%, store median sales 16.1%, DayOfWeek 6.2%, DayOfYear 3.1%, store Saturday ratio 2.7%, Day of month 2.5%. Store level (~59% with mean + median, correlated) dominates; promo and calendar carry the rest.

**15. Where does the model make mistakes?**
Fold 3: RMSPE is highest on Sundays (16.7%, only 193 open store-days) and Saturdays (15.7%); promo days are actually slightly easier (11.6% vs 12.6% on non-promo days) because the promo effect is large and predictable; store types a (12.7%) and c (12.5%) carry the most error, while small-sample type b (17 stores) is lowest at 10.1%. July (12.6%) is harder than June (11.0%). There is a +1.87% bias — the model over-forecasts as sales step down into July, with positive bias on weekdays (up to +5.8% on Saturdays) and −5.3% on Sundays.

## D. Inventory simulator

**16. Explain the inventory policy.**
Periodic review, order-up-to (R, S): review every R days (default 7), order enough to bring the inventory position to S = forecast over the next R + L days + safety stock. Safety stock = z × σ × sqrt(R + L), with z from the target service level and σ the store's forecast RMSE from the backtest (shrunk toward global RMSE). Lead time L = 7 days. Unmet demand is lost; holding cost is 0.05% of inventory value per day; stockout cost is the 25% margin on lost sales.

**17. What are the default results?**
95% service target: fill rate 99.83%, stockout days 0.48%, average inventory 36,480 per store (5.3 days of supply), holding cost 0.30% of demand, lost margin 0.04%, total cost 0.35% of demand, net contribution 24.65% of demand.

**18. What was the surprising finding?**
Service level is cheap at store level — raising the target from 80% to 99.5% moves holding cost only 0.28% → 0.33% of demand while stockout days fall 1.15% → 0.12%. Because the store-level forecast is accurate relative to daily demand (~6,000), safety stock is small. The real inventory driver is lead time: at 95% service, 2-day lead time needs 4.1 days of supply vs 7.2 days at 14 days (total cost 0.25% vs 0.48%). So negotiate lead time before squeezing safety stock.

**19. Why is the achieved fill rate 99.8% when the service-level target is 95%?**
Cycle service level is the probability that a replenishment cycle does not stock out — a cycle covers ~14 days of demand (R + L). With daily σ around 12% of a day's sales, the 14-day demand has only ~3% relative uncertainty, so a z of 1.645 nearly eliminates stockouts and the unit fill rate (share of demand met) is even higher than the cycle service level. Fill rate and cycle service level are different measures.

**20. What does the curve look like if holding cost is higher or lead time longer?**
The simulator is live — change holding cost, margin, review period or lead time and the curves recompute. A higher holding rate or longer lead time increases the cost of inventory relative to stockout cost and shifts the trade-off toward lower service targets.

**21. What are the simulator's limitations?**
It's a stylised (R, S) policy in sales-value units: no minimum order quantities, shelf-life, capacity, back-orders, supplier reliability, quantity discounts or goodwill loss. Holding cost and margin are assumptions. Demand uncertainty is measured from the past six weeks and assumed stationary.

## E. Critique & judgment

**22. What is the biggest limitation of the forecasting model?**
No lags or external signals: weather, local events, marketing and holidays are absent beyond the dataset. The July bias shows the seasonal features aren't perfect. Test only covers 856 of 1,115 stores. And it's 2013–2015 data — the method is general, the numbers are not current.

**23. What would you do next?**
Short-horizon lag model (or blended with this long-horizon model), external signals, explicit trend/seasonality features or a month × store interaction to fix the July bias, quantile forecasts to size safety stock per store, SKU-level inventory with shelf-life and lead time per SKU, and a store holdout pilot before rollout.

**24. What did you learn?**
That validation design is the product. A flashy model with a leaky validation is worse than a simple model tested honestly. And that following what the simulation actually showed — lead time dominating service level — was more valuable than forcing the story I expected.
