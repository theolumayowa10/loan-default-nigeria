"""Turn model scores into lending decisions and money.

Simple, transparent profit model for one approved loan:
    repaid on time ("Good"):   lender earns the fee      = totaldue - loanamount
    not on time ("Bad"):       lender loses LGD * loanamount

LGD (loss given default) is not in the data. "Bad" means *not settled on time*, and some of
those loans are recovered later, so the default assumption is 50% of principal lost, with a
sensitivity analysis at 25% and 75%. Rejected loans earn and lose nothing.
"""
import numpy as np
import pandas as pd

DEFAULT_LGD = 0.5


def loan_profit(y, amount, totaldue, lgd=DEFAULT_LGD):
    y, amount, totaldue = map(np.asarray, (y, amount, totaldue))
    return np.where(y == 1, -lgd * amount, totaldue - amount)


def policy_profit(y, proba, amount, totaldue, threshold, lgd=DEFAULT_LGD):
    """Total profit when loans with predicted risk >= threshold are declined."""
    approve = np.asarray(proba) < threshold
    return float(loan_profit(y, amount, totaldue, lgd)[approve].sum())


def profit_curve(y, proba, amount, totaldue, lgd=DEFAULT_LGD, grid=None):
    grid = np.linspace(0.02, 1.0, 99) if grid is None else grid
    rows = []
    for t in grid:
        approve = np.asarray(proba) < t
        rows.append({"threshold": t,
                     "profit": policy_profit(y, proba, amount, totaldue, t, lgd),
                     "approval_rate": approve.mean(),
                     "bad_rate_approved": np.asarray(y)[approve].mean() if approve.any() else 0.0})
    return pd.DataFrame(rows)


def best_threshold(y, proba, amount, totaldue, lgd=DEFAULT_LGD):
    curve = profit_curve(y, proba, amount, totaldue, lgd)
    return float(curve.loc[curve["profit"].idxmax(), "threshold"])
