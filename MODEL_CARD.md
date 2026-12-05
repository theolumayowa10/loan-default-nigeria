# Model card: SuperLender repeat-loan default model

## Model details
- **Type:** LightGBM gradient-boosted trees (150 trees, 7 leaves, learning rate 0.03, `scale_pos_weight` for class imbalance), chosen over logistic regression and XGBoost on 5-fold cross-validated ROC-AUC.
- **Output:** a risk score from 0 to 1. Because training is class-weighted, it ranks risk but is **not a calibrated probability**.
- **Decision rule:** decline if score ≥ 0.60, the threshold that maximised profit on out-of-fold training predictions, assuming 50% loss given default.
- **Author:** Mayowa, as a portfolio project. Version 1.0, December 2026.

## Intended use
- **Intended:** to demonstrate how a digital lender could score *returning* customers' loan applications from their repayment history, and how the cut-off is set from business economics.
- **Not intended:** real credit decisions. The data is from 2017, from a single lender, and covers repeat borrowers only. First-time applicants have no repayment history, and the model was not trained on them.

## Training data
- Data Science Nigeria Challenge #1 (Zindi): 4,368 loans approved in July 2017 by SuperLender, a Nigerian digital lender. The data also includes 18,183 earlier loans by the same customers (Jan 2016 to Jul 2017) and customer demographics, the latter available for 75% of customers.
- **Target:** "Bad" means the loan was not settled on time (21.8% of loans). It does not necessarily mean a write-off.
- **Split:** 80/20 stratified: 3,494 training loans and 874 test loans.

## Features (36)
- **Repayment history (most predictive):** days late on the last 3 loans, worst lateness, share repaid late, past term or early, tenure, days since last loan.
- **Application:** amount, fee rate, term, loan number, referral, size relative to past loans.
- **Profile:** age, bank, account type, employment, education, whether in Lagos (from GPS).
- **Leakage control:** only earlier loans approved before the scored loan are used. This is unit-tested in `tests/`.

## Performance (874 held-out test loans)
| Metric | Value |
|---|---|
| ROC-AUC | 0.743 (5-fold CV on training data: 0.711) |
| PR-AUC | 0.453 (base rate 0.22) |
| At threshold 0.60 | 18% of applicants declined, 40% of defaulters caught, 48% of declines are true defaulters |
| Profit vs approving everyone | +₦186k (+18%) at 50% LGD; +₦403k at 75% LGD; −₦32k at 25% LGD with the threshold unchanged |

Logistic regression (test ROC-AUC 0.741) is statistically indistinguishable and would be a reasonable, more transparent production choice.

## Fairness and ethical considerations
- **Age is a model input**, and younger borrowers get higher scores. On the test set, under-30s were declined at 22% versus 16 to 19% for older groups, in line with their higher real default rate (28% vs 17 to 18%). Their false-decline rate was 14.2% versus about 12.7% for older groups. Before any real use, a lender should check whether using age is permitted under its regulator's rules (for example the CBN consumer protection framework) and whether the benefit justifies it.
- **Region:** borrowers outside Lagos are declined somewhat more, tracking their higher default rate.
- Group samples are small (77 to 386 loans), so the audit is indicative only.
- Declined applicants should be given a reason. Per-applicant SHAP explanations, shown in the demo app, support that.

## Limitations
- Small (4.4k loans), one lender, one month of applications in 2017: performance may not hold for other lenders, products or later periods (drift).
- No credit bureau, income or transaction data, which caps achievable accuracy.
- The loss-given-default assumption drives the threshold. Re-tune it with the lender's real recovery data (`src/business.py`).
- Scores are not calibrated. Add isotonic calibration before using them as probabilities.
