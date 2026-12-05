# Should this loan be approved? Default prediction for a Nigerian digital lender

Predicting which **returning customers of SuperLender**, a real Nigerian digital lender, will fail to repay their next loan on time, and turning those predictions into a **profit-maximising approval policy**. Built on 4,368 real loans plus 18,183 earlier loans of the same customers.

****▶ Live demo:** [mtolu-loan-default.streamlit.app](https://mtolu-loan-default.streamlit.app)

![Expected profit vs decision threshold](reports/figures/profit_curve.png)

## Results at a glance

| Model | CV ROC-AUC | Test ROC-AUC | Test PR-AUC | Test profit vs approve-all* |
|---|---|---|---|---|
| Logistic Regression | 0.709 | 0.741 | 0.457 | +₦189k |
| **LightGBM (selected)** | **0.711** | **0.743** | 0.453 | **+₦186k** |
| XGBoost | 0.711 | 0.729 | 0.453 | +₦183k |

*On 874 held-out loans. Approving everyone earns ₦1.06M, assuming 50% of a defaulted loan's principal is lost.

- **+18% profit:** declining the riskiest 18% of applicants raises profit from ₦1.06M to ₦1.25M on the test loans. If defaults are costlier (75% loss), the gain doubles to +₦403k.
- **Repayment behaviour beats demographics:** customers who were once more than 10 days late default at about 40%, versus 15% for those never late. Lateness on the last three loans is the model's top feature.
- **Simple models hold up:** a well-engineered logistic regression matches gradient boosting on this small dataset, which is worth knowing in a regulated setting where explainability matters.
- Includes a **fairness audit** by age and region, a **[model card](MODEL_CARD.md)**, **unit tests**, and an interactive **Streamlit app** with per-applicant SHAP explanations.

## The business problem

Nigerian digital lenders approve small, short-term loans (₦10k to ₦60k over 15 to 90 days) within minutes, usually with no credit bureau file. More than one in five loans in this data was not repaid on time. Every default loses principal, but every wrongly declined good customer loses a 15 to 30% fee. The goal is therefore not just to *predict* default, but to choose **who to approve so that total profit is highest**.

## Data

[Data Science Nigeria Challenge #1: Loan Default Prediction](https://zindi.world/competitions/data-science-nigeria-challenge-1-loan-default-prediction/data) on Zindi, provided by SuperLender.

| Table | Rows | What it holds |
|---|---|---|
| `trainperf` | 4,368 | the loan being scored (July 2017) and whether it was repaid on time |
| `trainprevloans` | 18,183 | every earlier loan of those customers, with due, repaid and closed dates |
| `traindemographics` | 4,346 | birth date, bank, account type, GPS location, employment, education |

> **The data is not included in this repository.** Zindi's rules do not allow it to be republished. Download it yourself (free account) and follow [`data/raw/README.md`](data/raw/README.md).

## Key findings from EDA

![Default rate by past lateness](reports/figures/eda_default_by_history.png)

1. **Past lateness is the strongest signal**: 15% default if never late, about 40% if ever more than 10 days late.
2. **Entry-level ₦10k loans are the riskiest** (27% default vs 13 to 16% for larger loans), and risk falls as the relationship matures, from 25% on a 2nd loan to 16% on an 11th or later loan.
3. **The lender already prices risk**: the 30% fee tier has the most defaults.
4. **Profile data is thin**: a quarter of customers have no demographics and education is 86% missing. Younger borrowers (≤25) default more (30%).

Full analysis: [`notebooks/01_eda.ipynb`](notebooks/01_eda.ipynb)

## Feature engineering

The main work is turning the earlier-loans table into one row of behavioural features per application (`src/features.py`):

| Group | Examples |
|---|---|
| Recent behaviour | average days late on the last 3 loans, days late on the most recent loan, share of the last 3 loans repaid late |
| Lifetime behaviour | worst lateness ever, share repaid late, share closed after term, share repaid early |
| Relationship | months since first loan, days since last loan closed, number of earlier loans |
| This application | amount, fee rate, term, amount relative to the largest and the last earlier loan |
| Profile | age at application, bank, account type, employment, education, whether in Lagos (from GPS) |

**Leakage guard:** only loans approved *before* the scored loan are used. This is enforced in code and covered by a unit test.

## Modelling approach

- 80/20 stratified split. The test set is touched once, for the final numbers.
- **Baseline:** logistic regression (median imputation with missing-value flags, scaling, one-hot encoding, class weights).
- **Gradient boosting:** LightGBM and XGBoost with native categorical handling and `scale_pos_weight`, tuned by randomized search with 5-fold CV.
- **Model choice** on cross-validated ROC-AUC.
- **Threshold choice on profit:** each model's cut-off maximises profit on out-of-fold training predictions (`src/business.py`).

## Business impact and threshold

| Loss given default | Approve everyone | Model (threshold 0.60) | Uplift |
|---|---|---|---|
| 25% | ₦1.71M | ₦1.68M | −₦32k (a looser threshold of 0.76 gives +₦43k) |
| **50% (assumed)** | **₦1.06M** | **₦1.25M** | **+₦186k (+18%)** |
| 75% | ₦0.40M | ₦0.81M | +₦403k (+100%) |

The value of the model depends on how costly defaults really are, so the threshold should be set from the lender's actual recovery data. That is a one-line change.

<p float="left">
  <img src="reports/figures/confusion_matrix.png" width="40%" />
  <img src="reports/figures/roc_pr_curves.png" width="58%" />
</p>

## Explainability (SHAP)

![SHAP beeswarm](reports/figures/shap_beeswarm.png)

- Recent and worst-ever lateness push risk up the most.
- Long-standing customers and early repayers are lower risk.
- Higher fees signal higher risk, consistent with the lender's own pricing.
- Applying for much less than your previous maximum is a strong low-risk signal.

## Fairness audit

| Group | Test loans | Actual default rate | Declined | Good customers wrongly declined |
|---|---|---|---|---|
| Age < 30 | 197 | 28.4% | 22.3% | 14.2% |
| Age 30–39 | 386 | 16.6% | 16.1% | 12.7% |
| Age 40+ | 77 | 18.2% | 19.5% | 12.7% |
| Lagos | 317 | 18.0% | 15.5% | 11.5% |
| Outside Lagos | 343 | 22.5% | 21.0% | 14.7% |

Differences in decline rates track differences in actual default rates. Error rates for good customers are close across groups. Age is a model input, so its use should be reviewed against the lender's regulatory obligations. See the [model card](MODEL_CARD.md).

## Demo app

```bash
streamlit run app/streamlit_app.py
```

Pick an example applicant or enter your own, see the risk score and the approve or decline decision, move the threshold, and read a SHAP explanation of *why*. A second tab shows model performance. The trained model ships in `models/`, so the app runs without the raw data.

## Project structure

```
├── app/streamlit_app.py      # interactive demo
├── data/raw/README.md        # how to get the data (not included)
├── models/best_model.joblib  # trained LightGBM + threshold
├── notebooks/
│   ├── 01_eda.ipynb          # exploratory analysis
│   └── 02_modeling.ipynb     # results, business impact, SHAP, fairness
├── reports/                  # metrics, comparison table, figures
├── src/
│   ├── data.py               # load the three tables (CSV or zip)
│   ├── features.py           # feature engineering with leakage guard
│   ├── business.py           # profit model and threshold selection
│   ├── train.py              # tuning, threshold, model comparison
│   └── evaluate.py           # curves, profit, SHAP, fairness audit
├── tests/                    # pytest unit tests
├── MODEL_CARD.md
├── requirements.txt          # app runtime (pinned, used by Streamlit Cloud)
└── requirements-dev.txt      # + training, notebooks, tests
```

## Reproduce

```bash
python -m venv .venv && source .venv/bin/activate     # Windows: .venv\Scripts\activate
pip install -r requirements-dev.txt
# put the Zindi files in data/raw/ (see data/raw/README.md)
pytest                    # unit tests (use a small hand-made fixture, no data needed)
python -m src.train       # about 15 seconds
python -m src.evaluate
streamlit run app/streamlit_app.py
```

## Limitations and next steps

- One lender, one month of applications (2017), and repeat customers only. First-time borrowers need a different model.
- No bureau, income or mobile-money data, which caps accuracy (ROC-AUC around 0.74).
- Next: probability calibration, a cost matrix fitted to real recovery data, time-based validation, and monitoring for drift.

## Acknowledgements

Data: SuperLender and Data Science Nigeria via Zindi, used under the competition's terms and not redistributed.
