"""Feature engineering: one row per current loan, built from three tables.

1. Current loan application (trainperf): amount, fee, term, loan number, referral.
2. Borrower profile (traindemographics): age, bank, employment, education, GPS.
3. Repayment history (trainprevloans): how this borrower repaid earlier loans.

Leakage guard: only previous loans approved *before* the current loan are used.
"""
import numpy as np
import pandas as pd

TARGET = "default"
ID = "customerid"
CATEGORICAL = ["bank_account_type", "employment_status_clients",
               "level_of_education_clients", "bank_group"]

# Lagos bounding box (approx.) used to build a simple location feature.
LAGOS = dict(lat=(6.35, 6.75), lon=(2.7, 4.35))
TOP_BANKS = ["GT Bank", "First Bank", "Access Bank", "UBA", "Zenith Bank",
             "Diamond Bank", "EcoBank", "Stanbic IBTC", "Skye Bank", "Sterling Bank"]


def make_target(perf: pd.DataFrame) -> pd.Series:
    """1 = 'Bad' (loan not settled on time), 0 = 'Good'."""
    return perf["good_bad_flag"].str.strip().str.lower().eq("bad").astype(int)


def history_features(perf: pd.DataFrame, prev: pd.DataFrame) -> pd.DataFrame:
    p = prev.merge(perf[[ID, "approveddate"]].rename(columns={"approveddate": "cur_date"}),
                   on=ID, how="inner")
    p = p[p["approveddate"] < p["cur_date"]].copy()  # leakage guard

    p["days_late_first"] = (p["firstrepaiddate"] - p["firstduedate"]).dt.days
    p["late_first"] = (p["days_late_first"] > 0).astype(int)
    p["days_to_close"] = (p["closeddate"] - p["approveddate"]).dt.days
    p["closed_after_term"] = (p["days_to_close"] > p["termdays"]).astype(int)
    p["fee_rate"] = (p["totaldue"] - p["loanamount"]) / p["loanamount"]
    p["days_close_vs_due"] = (p["closeddate"] - p["firstduedate"]).dt.days
    p["paid_early"] = (p["days_late_first"] < -3).astype(int)
    p["recent_rank"] = p.groupby(ID)["approveddate"].rank(ascending=False)

    g = p.sort_values("approveddate").groupby(ID)
    feats = pd.DataFrame({
        "prev_n_loans": g.size(),
        "prev_avg_amount": g["loanamount"].mean(),
        "prev_max_amount": g["loanamount"].max(),
        "prev_last_amount": g["loanamount"].last(),
        "prev_avg_term": g["termdays"].mean(),
        "prev_avg_fee_rate": g["fee_rate"].mean(),
        "prev_late_share": g["late_first"].mean(),
        "prev_n_late": g["late_first"].sum(),
        "prev_avg_days_late": g["days_late_first"].mean(),
        "prev_max_days_late": g["days_late_first"].max(),
        "prev_last_days_late": g["days_late_first"].last(),
        "prev_overrun_share": g["closed_after_term"].mean(),
        "prev_avg_days_to_close": g["days_to_close"].mean(),
        "prev_avg_close_vs_due": g["days_close_vs_due"].mean(),
        "prev_early_share": g["paid_early"].mean(),
        "prev_last3_days_late": p[p["recent_rank"] <= 3].groupby(ID)["days_late_first"].mean(),
        "prev_last3_late_share": p[p["recent_rank"] <= 3].groupby(ID)["late_first"].mean(),
        "prev_last_close": g["closeddate"].max(),
        "prev_first_date": g["approveddate"].min(),
    })
    return feats.reset_index()


def build_features(tables: dict) -> pd.DataFrame:
    """Return a modelling frame: one row per current loan, with TARGET if available."""
    perf, prev = tables["perf"].copy(), tables["prev"].copy()
    # A few customers appear more than once in the demographics file; keep one row each.
    demo = tables["demo"].drop_duplicates(ID)
    df = perf.merge(demo, on=ID, how="left").merge(history_features(perf, prev), on=ID, how="left")

    # Current loan
    df["fee_rate"] = (df["totaldue"] - df["loanamount"]) / df["loanamount"]
    df["referred"] = df["referredby"].notna().astype(int)
    df["approval_hour"] = df["approveddate"].dt.hour
    df["approval_weekday"] = df["approveddate"].dt.weekday
    df["amount_vs_prev_max"] = df["loanamount"] / df["prev_max_amount"]
    df["amount_vs_prev_last"] = df["loanamount"] / df["prev_last_amount"]
    df["days_since_last_close"] = (df["approveddate"] - df["prev_last_close"]).dt.days
    df["customer_tenure_days"] = (df["approveddate"] - df["prev_first_date"]).dt.days
    df["missing_history"] = df["prev_n_loans"].isna().astype(int)

    # Borrower profile
    df["age"] = (df["approveddate"] - df["birthdate"]).dt.days / 365.25
    df["has_demographics"] = df["birthdate"].notna().astype(int)
    lat, lon = df["latitude_gps"], df["longitude_gps"]
    df["in_lagos"] = (lat.between(*LAGOS["lat"]) & lon.between(*LAGOS["lon"])).astype(int)
    df["bank_group"] = df["bank_name_clients"].where(df["bank_name_clients"].isin(TOP_BANKS), "Other")
    for c in CATEGORICAL:
        df[c] = df[c].fillna("Unknown").astype(str)

    if "good_bad_flag" in df:
        df[TARGET] = make_target(df)
    return df


NUMERIC = [
    "loanamount", "totaldue", "termdays", "loannumber", "fee_rate", "referred",
    "approval_hour", "approval_weekday", "amount_vs_prev_max", "amount_vs_prev_last",
    "days_since_last_close", "customer_tenure_days", "missing_history",
    "prev_n_loans", "prev_avg_amount", "prev_max_amount", "prev_avg_term",
    "prev_avg_fee_rate", "prev_late_share", "prev_n_late", "prev_avg_days_late",
    "prev_max_days_late", "prev_last_days_late", "prev_overrun_share",
    "prev_avg_days_to_close", "prev_avg_close_vs_due", "prev_early_share",
    "prev_last3_days_late", "prev_last3_late_share", "age", "has_demographics", "in_lagos",
]
FEATURES = NUMERIC + CATEGORICAL


def model_frame(tables: dict):
    df = build_features(tables)
    X = df[FEATURES].copy()
    for c in CATEGORICAL:
        X[c] = X[c].astype("category")
    return X, df[TARGET], df
