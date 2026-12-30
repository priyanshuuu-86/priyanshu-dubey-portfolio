# Interview Q&A — Project 03 (Credit Default Risk)

> 26 questions, grouped by difficulty. Cover the answer, then say it out loud in your own words.

## A. Framing

**1. Tell me about this project in 60 seconds.**
Home Credit gives loans to people with thin credit files. I took 307,511 applications, 8.07% of which defaulted, joined the application data with each applicant's other-lender bureau history and previous Home Credit applications, and built 171 features. I benchmarked logistic regression against LightGBM on a stratified 20% holdout with 5-fold cross-validation on the training set. LightGBM reached AUC 0.781 versus 0.763 for logistic regression, with KS 0.421 and PR-AUC 0.272 against an 8% base rate. I then calibrated the probabilities with out-of-fold isotonic regression so the predicted PD matches reality — 8.08% predicted versus 8.07% actual — converted PD into a 600-point credit score with five bands, explained predictions with SHAP, and built a decision simulator that turns PD into approval rate, bad rate and expected profit.

**2. Why this dataset and why this project?**
Home Credit is the classic real-world credit-risk problem: multi-table, imbalanced, with a genuine business decision attached. The project shows the full chain a data scientist owns in credit: data prep, baseline, model, calibration, scorecard, explainability, decision economics.

**3. What was the hardest part?**
Making the probability trustworthy and making it useful. Anyone can fit LightGBM and report AUC. The harder parts were (a) calibration without leakage — fitting isotonic on out-of-fold predictions only, and (b) turning PD into a score, bands and a profit curve that a credit officer could actually use.

## B. Data & validation

**4. Walk me through the data.**
Three tables at different grains: `application_train` (307,511 applications, 122 columns), `bureau` (1.7M prior credits at other lenders), and `previous_application` (1.7M earlier Home Credit applications). The last two are many-to-one with applicants, so I aggregate them to one row per `SK_ID_CURR` — 20 and 17 features — before left-joining. Result: 171 features per application. Bureau covers 85.7% of applicants; previous applications cover 94.6%.

**5. What data-quality traps did you find?**
`DAYS_EMPLOYED = 365,243` is a sentinel for "unemployed / not applicable" — 55,374 rows. It's a fake number that would wreck the model, so I replaced it with missing and added a flag. `CODE_GENDER = XNA` (4 rows) and `ORGANIZATION_TYPE = XNA` are "not available" codes, treated as missing. And 70% of the housing/building columns are missing — I let LightGBM handle NaN natively and the logistic baseline drops columns over 60% missing.

**6. How did you validate?**
Stratified 80/20 train/holdout (61,503 applications, same 8.07% default rate). 5-fold stratified CV on the training set only, with early stopping on each fold's validation AUC — fold AUCs 0.775–0.778, mean 0.7766 ± 0.0012. The final model uses 781 trees on all training data. Holdout is touched once for the final numbers.

**7. How did you calibrate without leakage?**
Isotonic regression is fitted on the 5-fold out-of-fold predictions from the training set, then applied to the holdout. The holdout never influences the calibrator. If I'd fitted it on the holdout, the calibration metrics would be optimistic.

**8. Why not SMOTE or class weights?**
Because the metric that matters is a true probability. AUC is unaffected by ranking-preserving resampling, and resampling distorts the PD — a 50/50 oversampled model predicts 50% default, which is useless for expected profit. With 8% positives and 24,825 defaults, the data is large enough to learn the minority class without synthetic data.

**9. Did you engineer features?**
Yes, 12 of them: age, years employed, credit-to-income, annuity-to-income, credit term in months (credit ÷ annuity), income per person, goods-price minus credit, down-payment ratio, and three external-score combinations (mean, minimum, count). Plus the bureau aggregates (counts, overdue amount/days, debt-to-credit, credit-type mix) and previous-application behaviour (approval/refusal rate, amounts, term, days since decision).

## C. Model & metrics

**10. Why LightGBM and not logistic regression?**
Logistic regression is the benchmark because credit scorecards have used it for decades — it's interpretable and auditable. LightGBM wins because credit risk has nonlinearities and interactions: very long loan terms, missing bureau history, credit score × affordability. The gain is +1.8 AUC points (0.763 → 0.781) consistently across folds and in PR-AUC (0.252 → 0.272).

**11. Explain AUC, KS, PR-AUC and Brier.**
- AUC: probability a random defaulter is ranked above a random non-defaulter. 0.5 = random.
- KS: the maximum gap between the true-positive and false-positive rates along the ROC curve — the classic credit separation metric. 0.421.
- PR-AUC: precision–recall area. With an 8% base rate, random is 0.081; the model gets 0.272, 3.4× the base rate.
- Brier: mean squared error of the predicted probability — rewards ranking and calibration. 0.0661 vs 0.0807 for predicting the base rate.

**12. Why not report accuracy?**
Because predicting "no default" for everyone is 91.9% accurate and worthless. Accuracy hides the 8% minority we care about.

**13. What are the most important features?**
From SHAP: `EXT_SOURCE_MEAN` alone carries 15.3% of total SHAP magnitude. Then loan term (3.6%), gender (3.2%), employer/organisation type (3.1%), bureau debt-to-credit (2.8%), previous loan term (2.8%), car age (2.5%), previous annuity (2.4%), previous credit-to-application (2.4%), `EXT_SOURCE_1` (2.3%), education (2.3%), bureau max overdue (2.1%).

**14. Why does the model use gender and education? Is that fair?**
They carry predictive signal in this historical dataset, but they're protected attributes. A production model would need a fairness audit — disparate impact by gender and age, a retrain without protected attributes, and a comparison of AUC and approval rates. I flag this explicitly as a limitation rather than pretending the model is neutral.

**15. What is SHAP, in one minute?**
Shapley values from game theory: each feature gets its average contribution to the prediction across all possible orderings of features. Values are additive on the log-odds scale: base value (−2.894, a 5.2% PD) plus contributions equals the predicted log-odds. Global SHAP = mean absolute value per feature; local SHAP = why one applicant scored what they did. In the dashboard, e.g., an applicant with PD 99.3% (score 345) gets +1.48 log-odds from a very low external credit score, +0.19 from a large bureau overdue, +0.11 from loan term.

**16. Are SHAP values causal?**
No. They explain the model's prediction, not the effect of changing a feature. Say: "SHAP is an attribution, not a causal effect."

## D. Calibration, scorecard, decision

**17. Why do you need calibration if AUC is 0.78?**
AUC only measures ranking. The scorecard and the simulator use the probability itself: when I say this applicant has a 12% PD, the business needs 12 in 100 such applicants to default. After isotonic calibration the holdout mean predicted PD is 8.08% vs 8.07% actual, and each band's predicted PD matches its actual default rate within a few tenths of a percentage point — band E predicted 40.3% and delivered 41.7%.

**18. Did calibration actually help?**
Honestly, little on this data: raw LightGBM was already well calibrated (Brier 0.06612 vs 0.06614 calibrated). Isotonic buys a monotone PD mapping and a reliable tail, and costs a tiny AUC drop (0.78146 → 0.78123) from ties. I report both — checking whether the transformation helps is part of the job.

**19. Explain the score formula.**
`score = 600 − (20/ln 2) × ln(odds_bad / (1/50))`. At PD = 2% (odds 1:50) the score is 600. Every 20 points doubles the odds of default. Example: PD 8% → odds 0.087 → 4.35× base → ln 1.47 → score 558, the B/C boundary. Cut-offs: 4% → 579, 8% → 558, 15% → 537, 30% → 512; the 12% approval cut-off is 545.

**20. What do the bands show?**
A (PD <4%): 41.9% of applicants, 2.1% actual default. B (4–8%): 24.7%, 5.7%. C (8–15%): 18.0%, 10.6%. D (15–30%): 12.2%, 21.0%. E (>30%): 3.2%, 41.7%. So the riskiest 15.4% of applicants account for 48.1% of defaults — risk is concentrated and actionable.

**21. Explain the decision simulator.**
Per approved loan, expected profit as a share of principal is `(1 − PD) × margin − PD × LGD`. Break-even PD is `margin / (margin + LGD)`. With a 12% margin and 60% LGD, break-even is 16.7%. Per 1,000 applications, portfolio profit is `1,000 × approval rate × mean profit per approved loan`, in multiples of the average loan principal. At a 12% cut-off: 79.5% approved, 4.43% bad rate, 69.3× expected and 70.0× realised per 1,000 applications. Profit peaks at the 16.7% break-even PD (70.7×). The curve is flat between 8% and 16% — that's a risk-appetite decision.

**22. Why does approving everyone earn 61.9× and not lose money?**
Because the average applicant's PD (8.07%) is below the 16.67% break-even, so the average loan is profitable. Approving everyone still leaves money on the table — it includes applicants above break-even who destroy value individually, which is why the profit curve peaks at the break-even cut-off.

**23. Why is realised profit close to expected?**
Because the PD is calibrated. The expected profit uses calibrated PD per applicant; realised uses actual holdout outcomes. At the 12% cut-off they're 69.3× vs 70.0× — if calibration were poor, the gap would be large.

**24. What does the simulator ignore?**
Funding cost, capital requirements (RWA), prepayment, servicing and collections cost, product-level margin/LGD differences, timing of losses. It is a transparent decision layer, not a full P&L.

## E. Critique & judgment

**25. What are the biggest limitations?**
Only three of seven tables are used (behavioural tables excluded); no cost data, so profit is a share of principal with assumed margin/LGD; observational, not a policy experiment; fairness not audited; calibration is population-specific and needs monitoring; 2016–2018 data.

**26. What would you do next?**
Add the behavioural tables (installments, POS/cash, card balances, bureau monthly balance) — typically pushes AUC toward 0.78–0.80; run a fairness audit and retrain without protected attributes; model PD and LGD separately; move from approve/decline to risk-based pricing for bands C and D; monitor drift and calibration; run a champion/challenger test before changing the live policy.
