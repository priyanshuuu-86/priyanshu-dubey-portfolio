# Quiz — Project 03

Answer from memory first, then check. Target: 9/10.

**1.** How many applications and defaults are in the dataset, and what is the default rate? What is the holdout size?
**2.** Name three data-quality traps you handled in ETL and what you did about each.
**3.** Why aggregate `bureau` and `previous_application` before joining to applications?
**4.** What is the difference between ROC-AUC and PR-AUC, and why does PR-AUC matter more here? Give the numbers.
**5.** LightGBM AUC vs logistic regression AUC on the holdout — what are they, and how do you explain the gap?
**6.** Why must calibration be fitted on out-of-fold predictions? How does isotonic regression work?
**7.** What are mean predicted PD and actual default rate on the holdout? What does band E predict vs deliver?
**8.** Write the score formula. What does PDO = 20 mean, and what score corresponds to an 8% PD?
**9.** Write the expected-profit formula per loan and the break-even PD. With margin 12% and LGD 60%, what is the break-even PD? What happens at a 12% cut-off?
**10.** What is the top SHAP feature and its share of total magnitude? Name two limitations of SHAP and two limitations of this project.

---

## Answers

1. **307,511 applications**, **24,825 defaults = 8.07%**. Holdout = 20% stratified = **61,503** applications (same 8.07% default rate); train 246,008.
2. (a) `DAYS_EMPLOYED = 365,243` sentinel (55,374 rows) → replaced with missing + anomaly flag. (b) `CODE_GENDER = XNA` (4 rows), `ORGANIZATION_TYPE = XNA` → treated as missing (not a real category). (c) One-to-many tables `bureau` / `previous_application` → aggregated to one row per customer before join; also reviews of 70% missing housing columns handled natively by LightGBM and dropped (>60% missing) for the logistic baseline.
3. They are many-to-one with the applicant. A raw join would multiply each application into hundreds of rows (fan-out), inflating row counts and breaking the target. Aggregate to one row per `SK_ID_CURR` first (20 bureau features, 17 previous-application features), then left-join.
4. ROC-AUC measures ranking across all thresholds (0.5 = random); PR-AUC measures precision vs recall and focuses on the minority class. With an 8.07% base rate, random PR-AUC is 0.081; the model gets **0.272 = 3.4× base rate**. ROC-AUC is **0.781** (raw) / 0.781 calibrated.
5. Logistic regression **0.7631**, LightGBM **0.7815** raw / **0.7812** calibrated; 5-fold CV **0.7766 ± 0.0012**. The linear scorecard already captures most of the signal (external scores are largely additive); GBM adds nonlinearities and interactions (loan term, missing bureau history, affordability × score). KS 0.421 vs 0.392.
6. Fitting on holdout (or on the same data the model was trained on) leaks information and makes calibration metrics optimistic; OOF predictions come from models that never saw that row. Isotonic regression fits a **monotonic, non-parametric step function** mapping raw score/PD to calibrated PD (minimising squared error subject to monotonicity).
7. Mean predicted PD **8.08%** vs actual **8.07%**; mean absolute calibration error 0.38%; Brier 0.0661. Band E predicts **40.3%** and delivers **41.7%** actual default (1,954 applicants). Band A predicts 2.1% and delivers 2.1%.
8. `score = 600 − (20/ln2) × ln(odds_bad / (1/50))`. PDO 20 → every 20-point drop doubles the odds of default (higher score = safer). 8% PD → odds 0.087 → 4.35× base → ln 1.47 → score ≈ **558** (B/C boundary). 12% PD → 545; 30% → 512.
9. `profit per loan = (1 − PD) × margin − PD × LGD`; break-even PD = `margin / (margin + LGD)` = 0.12/0.72 = **16.67%**. At a 12% cut-off: approve **79.5%**, bad rate among approved **4.43%**, captures 43.6% of defaults, expected profit **69.3×** average principal per 1,000 applications (realised 70.0×). The profit-maximising cut-off is 16% PD (86.9% approved, 5.22% bad, 70.7×) — the curve is flat between 8% and 16%.
10. **`EXT_SOURCE_MEAN` = 15.32%** of total |SHAP|; then credit term (3.6%), gender (3.2%), organisation type (3.1%), bureau debt-to-credit (2.8%). SHAP limitations: explanations are not causal; correlated features share credit arbitrarily (SHAP splits credit between correlated drivers); values are relative to the model and population. Project limitations: only 3 of 7 tables used, no real cost/currency (profit in principal units with assumed margin/LGD), observational not causal, no fairness audit (gender/education used), calibration is population-specific, 2016–2018 historical data.

## Score yourself
- 9–10: interview-ready.
- 7–8: reread teach pack sections 6–11 and retake.
- ≤6: redo the quiz after reading the teach pack and running the pipeline once.
