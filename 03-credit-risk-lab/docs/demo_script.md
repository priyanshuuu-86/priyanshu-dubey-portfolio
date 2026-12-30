# Demo Script — Project 03 (5 minutes)

> Practise out loud twice. Every sentence is short enough to say without notes.

## 0. Setup
```bash
cd 03-credit-risk-lab
streamlit run dashboard/app.py
```

## 1. Overview (60 seconds)

"This is my credit default risk project — an explainable scorecard and decision simulator built on 307,511 Home Credit loan applications. About 8% of them defaulted.

The question is the one every lender has: who do we approve, at what price, and why?

I joined the application data with each applicant's credit-bureau history and their previous Home Credit applications, and engineered 171 features.

On a held-out 20% of applications, my LightGBM model gets **AUC 0.781** and **KS 0.421**, versus **0.763** for a logistic-regression scorecard. PR-AUC is **0.272** — 3.4 times the 8% base rate.

And the probability is real: after calibration the average predicted default probability is **8.08%** against an actual **8.07%**."

*Point to the score distribution.* "Good borrowers sit far to the right; defaulters sit to the left. The dashed lines are the band cut-offs."

## 2. Model Performance (60 seconds)

"Let me show the honest comparison. Logistic regression — the classic scorecard — gets AUC 0.763. LightGBM gets 0.781, and the 5-fold CV gives 0.777 with a standard deviation of 0.001, so this is not a lucky split.

Why only 1.8 points? Because the signal in credit data is mostly additive and the external credit scores carry most of it. The GBM earns its keep on the nonlinearities: very long loan terms, missing bureau history, and the interaction between credit score and affordability.

The PR curve matters more than ROC here: with only 8% defaults, PR-AUC is the demanding metric, and we're at 0.272.

Calibration is the part I'm most careful about: isotonic regression was fitted on out-of-fold training predictions only — never on the holdout. In fact the raw GBM was already well calibrated, 0.06612 Brier versus 0.06614 — so I report both rather than claim calibration added magic."

## 3. Risk Bands & Scorecard (50 seconds)

"The probability becomes a score: 600 points at a 2% PD, and every 20 points doubles the odds of default — that's the PDO set to 20. An 8% PD is 558 points.

The bands tell the business where the risk is: band A is 42% of applicants and defaults 2.1% of the time; band E is 3% of applicants and defaults 41.7% of the time. The riskiest 15% — bands D and E — account for **48% of all defaults**.

Predicted PD and actual default rate line up inside every band. That's the proof the score can be used for money."

## 4. Explainability (SHAP) (50 seconds)

"A lender has to say why. SHAP splits each prediction into contributions per feature.

Globally, the external credit score — the mean of the three EXT_SOURCE scores — carries **15%** of the model's influence on its own. Then loan term, gender, organisation type, bureau debt-to-credit and previous-loan behaviour. It reads like a credit analyst's checklist.

Locally, pick any applicant. This one has a PD of 99% and a score of 345: the low external credit score pushes risk up by 1.48 in log-odds, a large bureau overdue adds 0.19, and a 20-month term adds 0.11. Bar lengths are additive, so this is an audit trail for every decision."

## 5. Decision Simulator (60 seconds)

"Finally, the decision. Expected profit per loan is `(1 − PD) × margin − PD × LGD`. With a 12% margin and 60% loss-given-default, break-even is a **16.7% PD**.

At a 12% cut-off we approve **79.5%** of applicants with a **4.43%** bad rate and earn about **69 times the average loan principal per 1,000 applications** expected — 70 realised, so calibration holds.

But watch what happens when I move the cut-off to the break-even point: approval rises to 87%, the bad rate to 5.2%, and profit only goes from 69 to 70.7. The curve is **flat**. The choice between a 12% and a 16% cut-off is a risk-appetite and capital decision — the model makes that trade-off explicit instead of hiding it in a single number."

*Move margin or LGD once.* "If I raise LGD to 80%, break-even falls to 13% and the conservative cut-off starts leaving more profit on the table."

## 6. Close (20 seconds)

"So the deliverables are: a clean multi-table ETL, a benchmarked and calibrated model, a points scorecard with bands, SHAP explanations, a decision simulator that shows the money, and a dashboard that runs without the model file.

Next I'd add the behavioural tables, run a fairness audit on gender and education, and move from approve-or-decline to risk-based pricing for the middle bands."

## If you only have 2 minutes
Overview → AUC 0.781 vs 0.763 → calibration 8.08% vs 8.07% → "riskiest 15% = 48% of defaults" → simulator: 12% cut-off at 69×, flat at 16.7% break-even.

## Likely interruptions and one-line answers
- **"Why not just logistic regression?"** → "It's my benchmark at AUC 0.763; GBM is 0.781. The 1.8 points are the nonlinearities."
- **"Is the probability real?"** → "Mean predicted PD 8.08% vs actual 8.07%; band E predicts 40.3% and delivers 41.7%."
- **"Why 600 and 20 points?"** → "Convention: 600 at 2% PD, and 20 points per doubling of odds — so a score difference always means the same odds multiple."
- **"Is SHAP causal?"** → "No — it explains the model's prediction, not the effect of changing a feature."
- **"Biggest flaw?"** → "No cost data and no fairness audit yet; I'd add behavioural tables and test disparate impact before any real use."
