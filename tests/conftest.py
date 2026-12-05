"""Tiny hand-made fixture tables in the Zindi schema (for tests only, not real data)."""
import pandas as pd
import pytest


@pytest.fixture
def tables():
    perf = pd.DataFrame({
        "customerid": ["a", "b", "c"],
        "systemloanid": [10, 20, 30],
        "loannumber": [3, 2, 1],
        "approveddate": pd.to_datetime(["2017-07-20 10:00", "2017-07-21 15:00", "2017-07-22 09:00"]),
        "creationdate": pd.to_datetime(["2017-07-20 09:00", "2017-07-21 14:00", "2017-07-22 08:00"]),
        "loanamount": [20000.0, 10000.0, 10000.0],
        "totaldue": [24500.0, 13000.0, 11500.0],
        "termdays": [30, 30, 15],
        "referredby": [None, "x", None],
        "good_bad_flag": ["Good", "Bad", "Good"],
    })
    demo = pd.DataFrame({
        "customerid": ["a", "b", "b"],
        "birthdate": pd.to_datetime(["1985-01-01", "1990-06-01", "1990-06-01"]),
        "bank_account_type": ["Savings", "Other", "Other"],
        "longitude_gps": [3.38, 7.49, 7.49],
        "latitude_gps": [6.52, 9.06, 9.06],
        "bank_name_clients": ["GT Bank", "Some Microfinance Bank", "Some Microfinance Bank"],
        "bank_branch_clients": [None, None, None],
        "employment_status_clients": ["Permanent", None, None],
        "level_of_education_clients": [None, "Graduate", "Graduate"],
    })
    prev = pd.DataFrame({
        "customerid": ["a", "a", "a", "b"],
        "systemloanid": [1, 2, 99, 3],
        "loannumber": [1, 2, 4, 1],
        "approveddate": pd.to_datetime(["2017-05-01", "2017-06-01", "2017-08-30", "2017-06-10"]),
        "creationdate": pd.to_datetime(["2017-05-01", "2017-06-01", "2017-08-30", "2017-06-10"]),
        "loanamount": [10000.0, 10000.0, 30000.0, 10000.0],
        "totaldue": [13000.0, 13000.0, 34500.0, 11500.0],
        "termdays": [30, 30, 30, 15],
        "closeddate": pd.to_datetime(["2017-05-30", "2017-07-05", "2017-09-20", "2017-07-10"]),
        "referredby": [None, None, None, None],
        "firstduedate": pd.to_datetime(["2017-05-31", "2017-07-01", "2017-09-29", "2017-06-25"]),
        "firstrepaiddate": pd.to_datetime(["2017-05-30", "2017-07-05", "2017-09-20", "2017-07-10"]),
    })
    return {"perf": perf, "demo": demo, "prev": prev}
