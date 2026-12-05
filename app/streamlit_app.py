"""Streamlit demo: score a returning SuperLender customer's new loan application.

Run from the project root:  streamlit run app/streamlit_app.py
(needs models/best_model.joblib, created by `python -m src.train`)
"""
import json
import sys
from pathlib import Path

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import shap
import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
sys.path.append(str(ROOT))
from src.business import DEFAULT_LGD  # noqa: E402
from src.features import CATEGORICAL, FEATURES  # noqa: E402

PRESETS = {  # illustrative applicants, not real customers
    "Loyal, punctual customer": dict(amount=30000, term=30, fee=15.0, loannumber=9, referred=False,
        prev_max=30000, prev_last=30000, last3_late=-2.0, max_late=1, late_share=10, overrun_share=0,
        early_share=60, tenure_months=14, gap_days=5, age=36, account="Savings",
        employment="Permanent", education="Graduate", bank="GT Bank", lagos=True),
    "New customer, small loan": dict(amount=10000, term=30, fee=30.0, loannumber=2, referred=False,
        prev_max=10000, prev_last=10000, last3_late=0.0, max_late=0, late_share=0, overrun_share=0,
        early_share=0, tenure_months=1, gap_days=3, age=26, account="Savings",
        employment="Unknown", education="Unknown", bank="Other", lagos=False),
    "Slipping repayments": dict(amount=20000, term=30, fee=22.5, loannumber=4, referred=False,
        prev_max=20000, prev_last=10000, last3_late=12.0, max_late=25, late_share=67, overrun_share=33,
        early_share=0, tenure_months=5, gap_days=1, age=24, account="Savings",
        employment="Student", education="Unknown", bank="Access Bank", lagos=False),
}


@st.cache_resource
def load():
    bundle = joblib.load(ROOT / "models" / "best_model.joblib")
    model = bundle["model"]
    explainer = shap.TreeExplainer(model) if not hasattr(model, "named_steps") else None
    return bundle, explainer


def to_row(v, categories):
    n_prev = max(v["loannumber"] - 1, 1)
    fee = v["fee"] / 100
    r = {
        "loanamount": v["amount"], "totaldue": v["amount"] * (1 + fee), "termdays": v["term"],
        "loannumber": v["loannumber"], "fee_rate": fee, "referred": int(v["referred"]),
        "approval_hour": 12, "approval_weekday": 2,
        "amount_vs_prev_max": v["amount"] / v["prev_max"], "amount_vs_prev_last": v["amount"] / v["prev_last"],
        "days_since_last_close": v["gap_days"], "customer_tenure_days": v["tenure_months"] * 30.4,
        "missing_history": 0, "prev_n_loans": n_prev,
        "prev_avg_amount": (v["prev_max"] + v["prev_last"]) / 2, "prev_max_amount": v["prev_max"],
        "prev_avg_term": v["term"], "prev_avg_fee_rate": fee,
        "prev_late_share": v["late_share"] / 100, "prev_n_late": round(v["late_share"] / 100 * n_prev),
        "prev_avg_days_late": v["last3_late"], "prev_max_days_late": v["max_late"],
        "prev_last_days_late": v["last3_late"], "prev_overrun_share": v["overrun_share"] / 100,
        "prev_avg_days_to_close": v["term"] + max(v["last3_late"], -v["term"] / 2),
        "prev_avg_close_vs_due": v["last3_late"], "prev_early_share": v["early_share"] / 100,
        "prev_last3_days_late": v["last3_late"], "prev_last3_late_share": v["late_share"] / 100,
        "age": v["age"], "has_demographics": 1, "in_lagos": int(v["lagos"]),
        "bank_account_type": v["account"], "employment_status_clients": v["employment"],
        "level_of_education_clients": v["education"], "bank_group": v["bank"],
    }
    X = pd.DataFrame([r])[FEATURES]
    for c in CATEGORICAL:
        X[c] = pd.Categorical(X[c], categories=categories[c])
    return X


st.set_page_config(page_title="Loan Default Risk (Nigeria)", page_icon="₦", layout="wide")
bundle, explainer = load()
st.title("Should SuperLender approve this loan?")
st.caption(f"{bundle['name']} model trained on 4,368 real loans from a Nigerian digital lender "
           "(Data Science Nigeria / Zindi). Portfolio demo, not a credit decision tool.")

tab_score, tab_model = st.tabs(["Score an application", "Model performance"])
with tab_score:
    preset = st.selectbox("Start from an example applicant", list(PRESETS))
    p = PRESETS[preset]
    k = preset  # widget keys reset when the preset changes
    c1, c2, c3 = st.columns(3)
    with c1:
        st.markdown("**This application**")
        amount = st.select_slider("Loan amount (₦)", [10000, 15000, 20000, 25000, 30000, 40000, 50000, 60000],
                                  p["amount"], key=f"a{k}")
        term = st.selectbox("Term (days)", [15, 30, 60, 90], [15, 30, 60, 90].index(p["term"]), key=f"t{k}")
        fee = st.select_slider("Fee (% of amount)", [5.0, 7.5, 10.0, 11.25, 15.0, 20.0, 22.5, 30.0], p["fee"], key=f"f{k}")
        loannumber = st.number_input("This is the customer's loan number", 2, 30, p["loannumber"], key=f"n{k}")
        referred = st.checkbox("Referred by another customer", p["referred"], key=f"r{k}")
    with c2:
        st.markdown("**Repayment history**")
        prev_max = st.number_input("Largest earlier loan (₦)", 10000, 60000, p["prev_max"], 5000, key=f"pm{k}")
        prev_last = st.number_input("Most recent earlier loan (₦)", 10000, 60000, p["prev_last"], 5000, key=f"pl{k}")
        last3 = st.slider("Avg days late, last 3 loans (negative = early)", -15.0, 30.0, p["last3_late"], 0.5, key=f"l3{k}")
        max_late = st.slider("Worst days late on any loan", 0, 60, p["max_late"], key=f"ml{k}")
        late_share = st.slider("% of earlier loans repaid late", 0, 100, p["late_share"], key=f"ls{k}")
        overrun = st.slider("% of earlier loans closed after their term", 0, 100, p["overrun_share"], key=f"o{k}")
        early = st.slider("% of earlier loans repaid early", 0, 100, p["early_share"], key=f"e{k}")
        tenure = st.slider("Months since first loan", 0, 18, p["tenure_months"], key=f"ten{k}")
        gap = st.slider("Days since last loan was closed", 0, 120, p["gap_days"], key=f"g{k}")
    with c3:
        st.markdown("**Profile**")
        age = st.slider("Age", 20, 65, p["age"], key=f"ag{k}")
        cats = bundle["categories"]
        account = st.selectbox("Bank account type", cats["bank_account_type"],
                               cats["bank_account_type"].index(p["account"]), key=f"ac{k}")
        employment = st.selectbox("Employment", cats["employment_status_clients"],
                                  cats["employment_status_clients"].index(p["employment"]), key=f"em{k}")
        education = st.selectbox("Education", cats["level_of_education_clients"],
                                 cats["level_of_education_clients"].index(p["education"]), key=f"ed{k}")
        bank = st.selectbox("Bank", cats["bank_group"], cats["bank_group"].index(p["bank"]), key=f"b{k}")
        lagos = st.checkbox("Lives in Lagos", p["lagos"], key=f"lg{k}")

    v = dict(amount=amount, term=term, fee=fee, loannumber=loannumber, referred=referred, prev_max=prev_max,
             prev_last=prev_last, last3_late=last3, max_late=max_late, late_share=late_share,
             overrun_share=overrun, early_share=early, tenure_months=tenure, gap_days=gap, age=age,
             account=account, employment=employment, education=education, bank=bank, lagos=lagos)
    X = to_row(v, bundle["categories"])
    score = float(bundle["model"].predict_proba(X)[:, 1][0])

    st.divider()
    thr = st.slider("Decline if risk score is at least", 0.05, 0.95, float(bundle["threshold"]), 0.01,
                    help=f"Default {bundle['threshold']:.2f} maximises profit assuming {DEFAULT_LGD:.0%} of a "
                         "defaulted loan's principal is lost.")
    fee_naira = amount * fee / 100
    left, right = st.columns([1, 2])
    with left:
        st.metric("Default risk score", f"{score:.0%}")
        if score >= thr:
            st.error(f"Decline: score is at or above {thr:.0%}")
        else:
            st.success(f"Approve: score is below {thr:.0%}")
        st.write(f"If repaid on time the lender earns **₦{fee_naira:,.0f}**; at {DEFAULT_LGD:.0%} loss given "
                 f"default, a default costs about **₦{DEFAULT_LGD * amount:,.0f}**.")
        st.caption("The model is class-weighted, so the score ranks risk but is not a calibrated probability. "
                   "Base default rate: 22%.")
    with right:
        if explainer is not None:
            st.markdown("**Why this score?** Red pushes risk up, blue pushes it down")
            sv = explainer(X)
            if sv.values.ndim == 3:
                sv = sv[..., 1]
            fig = plt.figure()
            shap.plots.waterfall(sv[0], max_display=10, show=False)
            st.pyplot(fig, clear_figure=True)

with tab_model:
    metrics = json.loads((ROOT / "reports" / "metrics.json").read_text())
    st.subheader("Model comparison (874 held-out test loans)")
    st.dataframe(pd.read_csv(ROOT / "reports" / "model_comparison.csv", index_col=0).astype(float).round(3),
                 width="stretch")
    fig_dir = ROOT / "reports" / "figures"
    c1, c2 = st.columns(2)
    c1.image(str(fig_dir / "profit_curve.png"))
    c2.image(str(fig_dir / "roc_pr_curves.png"))
    c1.image(str(fig_dir / "confusion_matrix.png"))
    c2.image(str(fig_dir / "shap_importance.png"))
