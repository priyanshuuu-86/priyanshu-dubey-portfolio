# Teach Pack 03 · Credit Default Risk — Explainable Scorecard & Decision Simulator

> Read once end-to-end (~35 min), then give the demo script out loud twice. Everything you need to defend this project is here.

## 1. The 60-second story

> "Home Credit gives loans to people with little or no credit history. I took 307,511 applications — 8% of which defaulted — and joined the application data with each applicant's credit-bureau history and previous loan applications at Home Credit, engineering 171 features like credit-to-income, loan term and bureau overdue behaviour. I trained a logistic-regression scorecard as the benchmark and a LightGBM model on 5-fold cross-validation. On a 20% holdout the GBM got AUC 0.781 versus 0.763 for logistic regression, with KS 0.421 — and after isotonic calibration the predicted default probability matched reality: 8.08% predicted versus 8.07% actual. I then turned the probability into a 600-point credit score with five risk bands, where the riskiest 15% of applicants account for 48% of all defaults. SHAP explains each decision — external credit scores carry 15% of the model's influence — and a Streamlit decision simulator lets the business change the approval cut-off, margin and loss-given-default and see approval rate, bad rate and expected profit move. The key insight: with a 12% margin and 60% LGD, break-even is a 16.7% default probability, and a conservative 12% cut-off still earns 69 times principal per 1,000 applications at a 4.4% bad rate."

## 2. Business logic — why this project exists

A lender makes money by approving loans that get repaid and loses money on loans that default. Three jobs:
1. **Rank** applications by risk (who is more likely to default?).
2. **Quantify** that risk (what is the probability of default — PD?).
3. **Act and explain** (approve / decline / price, and say why).

Every technical choice in this project serves one of those three jobs:
- **AUC / KS / PR-AUC** → does the ranking work?
- **Calibration (isotonic) + Brier** → is the probability real?
- **Scorecard bands + SHAP** → can a credit officer act on it and explain it?
- **Decision simulator** → does the decision create value?

That's the story arc. If you remember nothing else, remember that the project goes from *prediction* to *decision*.

## 3. The data — tables and grain

| Table | Rows | Grain | Used for |
|---|---:|---|---|
| `application_train` | 307,511 | one loan application | TARGET, demographics, income, loan amount, annuity, EXT_SOURCE 1–3, housing flags, region ratings |
| `bureau` | 1,716,428 | one prior credit at another lender | aggregated to 20 features per applicant (counts, active/closed, overdue amounts/days, credit-type mix, debt-to-credit) |
| `previous_application` | 1,670,214 | one earlier Home Credit application | aggregated to 17 features (approval/refusal/cancel rates, amounts, annuity, term, days since last decision, credit-to-application, down-payment ratio) |

**TARGET:** 1 = client had payment difficulties (late payment on at least one of the first instalments), 0 = all other cases. **24,825 defaults / 307,511 = 8.07%** — an imbalanced target, but not extremely rare.

**Not used:** `bureau_balance`, `installments_payments`, `POS_CASH_balance`, `credit_card_balance`. Say: "Deliberately excluded to keep the pipeline reproducible in minutes; a production model would add the behavioural tables."

**Coverage:** bureau history exists for 85.7% of applicants; previous Home Credit applications for 94.6%. Missing is informative → `HAS_BUREAU_HISTORY` and `HAS_PREV_APPLICATION` flags.

## 4. ETL and cleaning — the decisions to mention

- **Sentinel value:** `DAYS_EMPLOYED = 365,243` means "unemployed / not applicable" (55,374 rows). It is a fake number that would destroy any model — replaced with missing and flagged (`FLAG_DAYS_EMPLOYED_ANOMALY`).
- **`CODE_GENDER = XNA`** (4 rows) → missing.
- **`ORGANIZATION_TYPE = XNA`** → missing (XNA is "not available", not a real employer type).
- **Aggregate before joining:** bureau and previous applications are many-to-one with the applicant. Joining raw rows would turn 307,511 applications into millions of rows and break everything. Roll up to one row per `SK_ID_CURR` first, then left-join.
- **Derived features (12):** `AGE_YEARS`, `EMPLOYED_YEARS`, `CREDIT_INCOME_RATIO`, `ANNUITY_INCOME_RATIO`, `CREDIT_TERM_MONTHS` (credit ÷ annuity ≈ loan term), `INCOME_PER_PERSON`, `GOODS_CREDIT_DIFF`, `DOWN_PAYMENT_RATIO`, `EXT_SOURCE_MEAN`, `EXT_SOURCE_MIN`, `EXT_SOURCE_COUNT`, `FLAG_DAYS_EMPLOYED_ANOMALY`.
- **Missing values:** 103 of 171 features have some missing; the top ones are building/housing flags (~70% missing). LightGBM handles NaN natively; the logistic baseline imputes the median and drops columns >60% missing.
- **Final table:** 307,511 rows × 173 columns = 171 features + `SK_ID_CURR` + `TARGET`.

## 5. Validation design — what an interviewer probes hardest

- **Stratified 80/20 train/holdout**, `random_state=42`. Holdout = **61,503** applications with the same 8.07% default rate. Holdout is used **once**, for final evaluation.
- **5-fold stratified CV on train only** → OOF AUC **0.7766 ± 0.0012** (folds 0.7750–0.7781). The tiny spread says the result is not a lucky split.
- **Early stopping in every fold** on that fold's validation AUC (100-round patience). Best iterations 643–806; final model uses **781 trees** on 100% of the training set (mean × 1.1).
- **Calibration without leakage:** isotonic regression is fitted on the 5-fold **out-of-fold** predictions of the training set, then applied to the holdout. If you fitted the calibrator on the holdout you would leak.
- **No target leakage:** every feature is known at application time; `SK_ID_CURR` is dropped from the model.

**Likely question: "Why not just use the holdout for everything?"** Because then the holdout is no longer a holdout. CV chooses/tunes, holdout evaluates.

## 6. Models — baseline first, then complexity

### Logistic regression baseline
- Why: credit scorecards have been logistic regressions for decades — interpretable, stable, auditable. It's the model to beat.
- How: median imputation + standardisation for numeric features (drop >60% missing), constant imputation + one-hot encoding (min frequency 1%) for categoricals → L2 logistic regression, max_iter 2,000.
- Result: holdout AUC **0.7631**, PR-AUC 0.2517, KS 0.392, Brier 0.06744.

### LightGBM
- Why: credit risk has strong nonlinearities and interactions (very long loan terms, missing bureau history, credit score × affordability). Gradient-boosted trees capture them and handle missing values and categoricals natively.
- Parameters: `learning_rate=0.03`, `num_leaves=31`, `min_child_samples=50`, `subsample=0.8` (with `subsample_freq=1`), `colsample_bytree=0.8`, `reg_alpha=0.1`, `reg_lambda=1.0`, up to 2,000 trees with early stopping. No `scale_pos_weight` — AUC/calibration are about ranking and true probabilities; artificially balancing the classes would distort PD.

### Results (holdout)

| Model | AUC | PR-AUC | KS | Brier |
|---|---:|---:|---:|---:|
| Logistic regression | 0.7631 | 0.2517 | 0.392 | 0.06744 |
| LightGBM (raw) | **0.7815** | **0.2786** | **0.4209** | 0.06612 |
| LightGBM (isotonic-calibrated) | 0.7812 | 0.2721 | 0.4195 | 0.06614 |

**How to talk about the gap:** "+1.8 AUC points over a linear scorecard doesn't sound huge, but the signal in credit data is largely additive and the external credit scores carry most of it. The GBM adds nonlinearities the linear model can't represent, and it is consistently better across folds."

## 7. Metrics — know every one cold

- **ROC-AUC** — probability a random defaulter is ranked above a random good borrower. 0.5 = random, 1 = perfect. Threshold-free; good for ranking.
- **KS (Kolmogorov–Smirnov)** — maximum gap between cumulative defaulters and cumulative non-defaulters (max(TPR − FPR)). Classic credit-risk separation metric; 0.42 is solid.
- **PR-AUC (average precision)** — precision vs recall. With an 8.07% base rate, PR-AUC is much more demanding than ROC-AUC: random = 0.081, our model 0.272 → **3.4× the base rate**.
- **Brier score** — mean squared error of predicted probability; rewards ranking *and* calibration. 0.0661 vs 0.0807 for always predicting the base rate.
- **Calibration** — when the model says 10%, do 10% default? Mean predicted PD 8.08% vs actual 8.07%; ECE 0.38%. Reliability curve in `03_calibration.png`.
- **Confusion-matrix outcomes** — explained in the simulator: approval rate = share approved; bad rate among approved = defaults / approvals; defaults captured = share of all defaults among approved.

**Why accuracy is not in the table:** predicting "no default" for everyone gives 91.9% accuracy and is useless. Say that.

## 8. Calibration — the part that separates a model from a PD

**Why:** the scorecard and the profit simulator need a *probability*, not just a ranking. AUC doesn't care if the probabilities are wrong; money does.

**How:** isotonic regression (monotone step function) fitted on 5-fold out-of-fold predictions; maps raw score → calibrated PD. Alternative: Platt scaling (logistic fit on the score) — smoother but less flexible.

**Honest result:** raw LightGBM was already well calibrated (Brier 0.06612 raw vs 0.06614 calibrated; mean PD 8.08% vs 8.07%). Isotonic adds a reliable tail and a monotone mapping, and costs a tiny AUC (ties, 0.78146 → 0.78123). **Say this:** "I report both because honesty about calibration matters more than claiming a transformation added value. It shows I checked instead of assuming."

**Check by band:** A 2.1% predicted vs 2.1% actual; B 5.8 vs 5.7; C 11.0 vs 10.6; D 20.5 vs 21.0; E 40.3 vs 41.7. That is the interview mic-drop number.

## 9. The scorecard — points, odds, bands

```
score = 600 − (20 / ln 2) × ln( odds_bad / (1/50) )
```

- **Why a score?** Credit officers don't want 0.0437; they want "573 points, band A". The points scale linearises odds so that a fixed point change always means the same multiplicative change in odds.
- **Base:** score 600 at PD = 2% (odds 1:50). **PDO = 20** → every 20 points doubles the odds of default.
- **Worked example:** PD 8% → odds 0.087 → 4.35× the base → ln 1.47 → 600 − 42.4 = **558** (B/C boundary).
- **Cut-offs:** 4% → 579; 8% → 558; 15% → 537; 30% → 512; 12% approval → **545**.
- **Bands:** A <4% · B 4–8% · C 8–15% · D 15–30% · E >30%.
- **Distribution (holdout 61,503):** A 41.9% / 2.1% actual; B 24.7% / 5.7%; C 18.0% / 10.6%; D 12.2% / 21.0%; E 3.2% / 41.7%.
- **Concentration:** D + E = 15.4% of applicants → **48.1% of defaults**; A + B = 66.7% → 28.2% of defaults.

## 10. SHAP — explaining the model

- **What it is:** Shapley values from game theory. Each feature's contribution to a prediction, in log-odds, averaged fairly over all orderings of features. Additive: `base value + sum(contributions) = predicted log-odds`.
- **Global (what drives the model):** `EXT_SOURCE_MEAN` 15.3% of total |SHAP|; then `CREDIT_TERM_MONTHS` 3.6%, `CODE_GENDER` 3.2%, `ORGANIZATION_TYPE` 3.1%, `BUREAU_DEBT_TO_CREDIT` 2.8%, `PREV_CNT_PAYMENT_MEAN` 2.8%, `OWN_CAR_AGE` 2.5%, `PREV_AMT_ANNUITY_MEAN` 2.4%, `PREV_CREDIT_TO_APPLICATION` 2.4%, `EXT_SOURCE_1` 2.3%, `NAME_EDUCATION_TYPE` 2.3%, `BUREAU_AMT_MAX_OVERDUE` 2.1%.
- **Local (why this applicant):** the dashboard picks an applicant (e.g. top-risk, PD 99.3%, score 345) and shows the 12 largest contributors: e.g. weak external credit score (mean 0.02) pushes risk up by +1.48 log-odds; bureau max overdue 22,381 adds +0.19; a 19.6-month term +0.11. Teal bars push risk down.
- **Base value:** −2.894 log-odds → 5.2% PD (the average applicant).
- **Why the model is credible:** it relies mainly on external credit scores and affordability/prior-credit behaviour — like a credit analyst. It does not use protected attributes *directly* by design, but gender/education do carry signal → fairness audit needed.

**Curveball: "SHAP values are not causal."** True — they explain the model's prediction, not what would happen if you changed the applicant's income. Say that.

## 11. Decision simulator — from PD to money

**Per approved loan, as a share of principal:**
```
expected profit = (1 − PD) × margin − PD × LGD
break-even PD   = margin / (margin + LGD)
```
With **margin 12%, LGD 60%** → break-even PD = 0.12 / 0.72 = **16.67%**.

**Portfolio (per 1,000 applications, in multiples of average loan principal):**
```
profit per 1,000 applications = 1,000 × approval_rate × mean profit per approved loan
```

**Results (holdout, default assumptions):**

| Cut-off | Approval rate | Bad rate among approved | Defaults captured | Expected profit / 1,000 | Realised / 1,000 |
|---|---:|---:|---:|---:|---:|
| Approve everyone | 100% | 8.07% | 100% | 61.9× | 62.0× |
| 5% PD | 53.6% | 2.61% | 17.3% | 54.1× | 54.3× |
| **12% PD (default policy)** | **79.5%** | **4.43%** | **43.6%** | **69.3×** | **70.0×** |
| 16% PD (profit-maximising) | 86.9% | 5.22% | — | **70.7×** | 71.7× |

**Why the profit-maximising cut-off is the break-even PD:** every applicant with PD below break-even has positive expected value, so approving them adds profit; above break-even they subtract. The curve peaks at the break-even PD and is **flat** around it — 12% vs 16% differs by only ~1.4× principal per 1,000 applications. **Say:** "This flatness is the finding. The choice between 12% and 16% is a risk-appetite and capital decision — the model makes the trade-off explicit."

**Expected vs realised:** expected uses calibrated PD; realised uses actual holdout outcomes. They are close (69.3 vs 70.0 at 12%) — evidence that calibration is honest. A big gap would signal miscalibration.

**What the simulator ignores (say this):** funding cost, capital requirements, prepayment, servicing and collections cost, product-level differences in margin/LGD, and the fact that default timing affects loss.

## 12. Dashboard

6 pages:
1. **Overview** — KPIs (AUC, PR-AUC, approval at 12%, risk concentration), score distribution, top SHAP drivers, three "what this proves" cards.
2. **Model Performance** — model comparison table, ROC, PR curve, calibration, 5-fold CV table.
3. **Risk Bands & Scorecard** — predicted vs actual default by band, band table, score formula and worked example, segment defaults (interactive split selector).
4. **Explainability (SHAP)** — global importance bar chart, how-to-read card, local applicant explorer with filters and per-feature contributions.
5. **Decision Simulator** — sliders for cut-off, margin, LGD; live KPIs; profit curve vs benchmarks; risk-band economics; policy commentary.
6. **Methodology** — joins, feature engineering, validation, metric definitions, formulas, limitations, reproduce steps.

## 13. What I'd improve / next steps

- **Add behavioural tables** (installments, POS/cash, credit-card balances, bureau monthly balance) — typically lifts AUC toward ~0.78–0.80+.
- **Fairness audit:** disparate impact by gender/age, retrain without protected features, compare AUC and approval rates; document.
- **Probability of default + loss given default separately:** a two-model expected-loss framework instead of one margin/LGD assumption.
- **Risk-based pricing:** price band C/D rather than decline; compute the optimal rate per band.
- **Monitoring:** PSI on features, calibration drift, approval/bad-rate monitoring, frozen scorecard versioning.
- **Causal test:** champion/challenger or randomised holdout to measure the effect of the new policy on realised losses.
- **Reject inference** if deploying on approved-only data (this dataset has known outcomes for all applications).

## 14. Glossary you must know cold

- **PD** — probability of default.
- **LGD** — loss given default (share of principal lost if the borrower defaults).
- **Break-even PD** — PD at which expected profit is zero: margin / (margin + LGD).
- **Scorecard / PDO** — points scale where a fixed point drop corresponds to a fixed odds multiple; PDO 20 = 20 points per doubling of odds.
- **Calibration** — predicted probability matches observed frequency. **Isotonic regression** — non-parametric monotone mapping. **Platt scaling** — logistic fit.
- **ROC-AUC / PR-AUC / KS / Brier** — see section 7.
- **OOF (out-of-fold) predictions** — predictions for each training row from a model that did not see it; used here to fit calibration without leakage.
- **Data leakage** — information from the future/test set sneaking into training or calibration.
- **SHAP / Shapley value** — additive attribution of a prediction to features, on the log-odds scale.
- **Stratified split / k-fold CV** — preserves the class ratio in each split/fold.
- **Sentinel value** — a placeholder number that means "missing" (here 365,243 days employed).
- **Class imbalance** — the minority class is rare (8% defaults). Accuracy is misleading; use AUC/PR-AUC and calibration.
