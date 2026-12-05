"""Train, tune and compare models on the SuperLender data; save the selected model.

Run from the project root:  python -m src.train
"""
import json
from pathlib import Path

import joblib
import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (average_precision_score, f1_score, precision_score,
                             recall_score, roc_auc_score)
from sklearn.model_selection import (RandomizedSearchCV, StratifiedKFold,
                                     cross_val_predict, train_test_split)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from xgboost import XGBClassifier

from src.business import best_threshold, policy_profit
from src.data import load_tables
from src.features import CATEGORICAL, NUMERIC, model_frame

ROOT = Path(__file__).resolve().parents[1]
SEED = 42


def candidates(y):
    pos_weight = (y == 0).sum() / (y == 1).sum()
    cv = StratifiedKFold(5, shuffle=True, random_state=SEED)
    prep = ColumnTransformer([
        ("num", Pipeline([("imp", SimpleImputer(strategy="median", add_indicator=True)),
                          ("sc", StandardScaler())]), NUMERIC),
        ("cat", OneHotEncoder(handle_unknown="ignore", min_frequency=20), CATEGORICAL),
    ])
    logreg = Pipeline([("prep", prep),
                       ("clf", LogisticRegression(max_iter=3000, class_weight="balanced", C=0.5))])
    lgbm = RandomizedSearchCV(
        lgb.LGBMClassifier(objective="binary", scale_pos_weight=pos_weight, random_state=SEED,
                           verbose=-1, n_jobs=1),
        {"n_estimators": [150, 300, 500], "learning_rate": [0.01, 0.03, 0.05],
         "num_leaves": [7, 15, 31], "min_child_samples": [20, 40, 80],
         "subsample": [0.7, 0.85, 1.0], "subsample_freq": [1],
         "colsample_bytree": [0.5, 0.7, 0.9], "reg_lambda": [0, 1, 5, 10]},
        n_iter=25, scoring="roc_auc", cv=cv, random_state=SEED, n_jobs=-1)
    xgb = RandomizedSearchCV(
        XGBClassifier(scale_pos_weight=pos_weight, enable_categorical=True, tree_method="hist",
                      eval_metric="auc", random_state=SEED, n_jobs=1),
        {"n_estimators": [150, 300, 500], "learning_rate": [0.01, 0.03, 0.05],
         "max_depth": [2, 3, 4, 5], "min_child_weight": [1, 5, 10],
         "subsample": [0.7, 0.85, 1.0], "colsample_bytree": [0.5, 0.7, 0.9],
         "reg_lambda": [1, 5, 10]},
        n_iter=25, scoring="roc_auc", cv=cv, random_state=SEED, n_jobs=-1)
    return {"Logistic Regression": logreg, "LightGBM": lgbm, "XGBoost": xgb}


def main():
    X, y, df = model_frame(load_tables())
    idx_train, idx_test = train_test_split(df.index, test_size=0.2, stratify=y, random_state=SEED)
    X_tr, X_te, y_tr, y_te = X.loc[idx_train], X.loc[idx_test], y.loc[idx_train], y.loc[idx_test]
    amt_tr, due_tr = df.loc[idx_train, "loanamount"], df.loc[idx_train, "totaldue"]
    amt_te, due_te = df.loc[idx_test, "loanamount"], df.loc[idx_test, "totaldue"]
    print(f"{len(X):,} loans, default rate {y.mean():.1%}; train {len(X_tr):,}, test {len(X_te):,}")

    cv = StratifiedKFold(5, shuffle=True, random_state=SEED)
    results, models, probas = {}, {}, {}
    for name, model in candidates(y_tr).items():
        model.fit(X_tr, y_tr)
        est = getattr(model, "best_estimator_", model)
        oof = cross_val_predict(est, X_tr, y_tr, cv=cv, method="predict_proba")[:, 1]
        # Decision threshold = the one that maximises profit on out-of-fold TRAINING predictions.
        thr = best_threshold(y_tr, oof, amt_tr, due_tr)
        p = est.predict_proba(X_te)[:, 1]
        pred = (p >= thr).astype(int)
        results[name] = {
            "cv_roc_auc": roc_auc_score(y_tr, oof),
            "test_roc_auc": roc_auc_score(y_te, p),
            "test_pr_auc": average_precision_score(y_te, p),
            "test_precision": precision_score(y_te, pred, zero_division=0),
            "test_recall": recall_score(y_te, pred),
            "test_f1": f1_score(y_te, pred),
            "threshold": thr,
            "test_profit": policy_profit(y_te, p, amt_te, due_te, thr),
            "best_params": getattr(model, "best_params_", None),
        }
        models[name], probas[name] = est, p
        print(name, {k: round(v, 4) for k, v in results[name].items() if isinstance(v, float)})

    baseline_profit = policy_profit(y_te, np.zeros(len(y_te)), amt_te, due_te, 1.01)
    table = pd.DataFrame(results).T.drop(columns="best_params")
    best = table["cv_roc_auc"].astype(float).idxmax()  # chosen on CV, not on the test set
    print(table.round(4).to_string(), f"\nSelected: {best}. Approve-all test profit: {baseline_profit:,.0f}")

    (ROOT / "models").mkdir(exist_ok=True)
    joblib.dump({"model": models[best], "threshold": results[best]["threshold"], "name": best,
                 "features": list(X.columns),
                 "categories": {c: list(X[c].cat.categories) for c in CATEGORICAL}},
                ROOT / "models" / "best_model.joblib")
    joblib.dump({"X_test": X_te, "y_test": y_te, "probas": probas, "models": models,
                 "test_frame": df.loc[idx_test], "best": best},
                ROOT / "models" / "eval_bundle.joblib")
    table.to_csv(ROOT / "reports" / "model_comparison.csv")
    (ROOT / "reports" / "metrics.json").write_text(json.dumps(
        {"best_model": best, "n_loans": int(len(X)), "default_rate": float(y.mean()),
         "approve_all_test_profit": baseline_profit, "results": results},
        indent=2, default=float))


if __name__ == "__main__":
    main()
