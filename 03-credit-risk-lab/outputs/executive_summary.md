# Executive Summary — Credit Default Risk Scorecard & Decision Simulator

**Prepared for:** Head of Credit Risk / Chief Risk Officer
**Data:** Home Credit Default Risk — 307,511 loan applications, 24,825 defaults (8.07%); 171 features from application, credit-bureau and previous-application history. Evaluation on a held-out 20% (61,503 applications).

---

## Situation
The credit team approves or declines every application without a consistent, explainable view of risk. Two questions matter: *can we rank applicants by default risk better than the current scorecard?* and *what approval policy creates the most value without taking uncontrolled risk?*

## What the data says

| Question | Answer | Evidence |
|---|---|---|
| How well does the model rank risk? | **Holdout AUC 0.781, KS 0.421** | LightGBM vs **0.763** logistic baseline (+1.8 pp); 5-fold CV 0.777 ± 0.001 |
| How well does it find defaults? | **PR-AUC 0.272** vs 0.081 base rate | 3.4× random; precision–recall is the honest metric at an 8% base rate |
| Can we trust the probability? | **Mean predicted PD 8.08% vs actual 8.07%** | Isotonic calibration on out-of-fold predictions; calibration error 0.38%; Brier 0.0661 |
| Does the score separate risk? | **Band A: 2.1% actual default · Band E: 41.7%** | Band A predicted 2.1%, E predicted 40.3% — calibration holds in the tail |
| Where is the risk concentrated? | **Bands D + E = 15.4% of applicants → 48.1% of defaults** | Bands A + B = 66.7% of applicants → 28.2% of defaults |
| What drives the decision? | **External credit score (15.3% of SHAP), then loan term, gender, employer type, bureau debt** | TreeSHAP on 3,000 holdout applicants; the model behaves like a credit analyst |
| What approval policy maximises value? | **Break-even PD 16.7%** at 12% margin / 60% LGD; profit peaks at **16%** cut-off (70.7× principal per 1,000 applications) | A conservative 12% cut-off still delivers **69.3×** with a **4.43%** bad rate and approves **79.5%** of applicants |

## Recommended actions
1. **Adopt a three-zone policy.** Auto-approve bands A and B at the 12% policy (66.7% of applicants, 3.4% combined actual default). Refer band C (18.0% of applicants, 10.6% actual default, 23.7% of defaults) for manual review or risk-based pricing. Decline or reprice bands D and E (15.4% of applicants, 21.0% and 41.7% actual default).
2. **Price the middle instead of declining it.** Break-even is a 16.7% PD, so band C and the lower half of D are profitable at the right rate. The decision simulator shows the profit curve is flat between 8% and 16% — the approval cut-off should be set by risk appetite and capital, not by a single “optimal” number.
3. **Put SHAP reasons on every decline.** Each decision can be explained by its top drivers (e.g. “thin external credit score + 20-year term”), which supports fair-treatment obligations and customer communication.
4. **Run a fairness audit before any pilot.** Gender and education carry signal (gender is 3.2% of SHAP magnitude). Test disparate impact by group, retrain without protected attributes and compare AUC and approval rates.
5. **Recalibrate and monitor.** Isotonic calibration is population-specific; monitor score drift, calibration and approval/bad rates monthly.

## Caveats
- Dataset is anonymised and historical (2016–2018); profit is expressed as a share of loan principal, not real currency. Margin (12%) and LGD (60%) are assumptions.
- Only application, bureau and previous-application tables are used; behavioural tables (installments, balances) are excluded.
- Observational analysis: the simulator applies a decision rule to predicted PD; no causal effect of approval policy is estimated.
- Fairness across protected groups is not audited in this version.
