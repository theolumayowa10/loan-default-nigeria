import numpy as np

from src.features import FEATURES, TARGET, build_features, history_features, model_frame


def test_one_row_per_current_loan(tables):
    df = build_features(tables)
    assert len(df) == len(tables["perf"])
    assert df["systemloanid"].is_unique


def test_target_mapping(tables):
    df = build_features(tables)
    assert df[TARGET].tolist() == [0, 1, 0]


def test_no_future_loans_leak_into_history(tables):
    h = history_features(tables["perf"], tables["prev"]).set_index("customerid")
    # customer a has a loan approved AFTER the current one (2017-08-30); it must be ignored
    assert h.loc["a", "prev_n_loans"] == 2
    assert h.loc["a", "prev_max_amount"] == 10000.0


def test_repayment_history_values(tables):
    h = history_features(tables["perf"], tables["prev"]).set_index("customerid")
    # a: paid 1 day early, then 4 days late
    assert h.loc["a", "prev_n_late"] == 1
    assert h.loc["a", "prev_max_days_late"] == 4
    assert np.isclose(h.loc["a", "prev_late_share"], 0.5)
    # b: 15 days late on first repayment
    assert h.loc["b", "prev_last_days_late"] == 15


def test_first_time_borrower_has_missing_history_flag(tables):
    df = build_features(tables).set_index("customerid")
    assert df.loc["c", "missing_history"] == 1
    assert df.loc["a", "missing_history"] == 0


def test_profile_features(tables):
    df = build_features(tables).set_index("customerid")
    assert df.loc["a", "in_lagos"] == 1 and df.loc["b", "in_lagos"] == 0
    assert df.loc["b", "bank_group"] == "Other"
    assert df.loc["c", "employment_status_clients"] == "Unknown"
    assert 32 < df.loc["a", "age"] < 33


def test_model_frame_columns(tables):
    X, y, _ = model_frame(tables)
    assert list(X.columns) == FEATURES
    assert len(X) == len(y) == 3


def test_business_profit_logic():
    from src.business import best_threshold, loan_profit, policy_profit
    y = np.array([0, 1, 0])
    amount = np.array([10000, 10000, 20000])
    due = np.array([13000, 13000, 24500])
    assert loan_profit(y, amount, due, lgd=0.5).tolist() == [3000, -5000, 4500]
    proba = np.array([0.1, 0.9, 0.2])
    assert policy_profit(y, proba, amount, due, threshold=1.01) == 2500  # approve all
    assert policy_profit(y, proba, amount, due, threshold=0.5) == 7500   # decline the bad one
    assert 0.2 < best_threshold(y, proba, amount, due) <= 0.9
