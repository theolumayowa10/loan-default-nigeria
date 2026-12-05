"""Evaluation, business impact and explainability figures.

Run after training, from the project root:  python -m src.evaluate
"""
import json
from pathlib import Path

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import shap
from sklearn.metrics import (ConfusionMatrixDisplay, confusion_matrix,
                             precision_recall_curve, roc_auc_score, roc_curve)

from src.business import policy_profit, profit_curve

ROOT = Path(__file__).resolve().parents[1]
FIG = ROOT / "reports" / "figures"
SERIES = ["#257de0", "#f47230", "#00b894"]
TEXT, MUTED, GRID = "#191919", "#666666", "#e5e5e5"
plt.rcParams.update({
    "figure.dpi": 110, "savefig.dpi": 150, "savefig.bbox": "tight", "axes.axisbelow": True,
    "axes.edgecolor": MUTED, "axes.labelcolor": TEXT, "axes.titlesize": 13,
    "axes.titleweight": "bold", "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.8,
    "xtick.color": MUTED, "ytick.color": MUTED, "lines.linewidth": 2,
    "legend.frameon": False, "font.size": 10,
})


def curves(y, probas):
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))
    for color, (name, p) in zip(SERIES, probas.items()):
        fpr, tpr, _ = roc_curve(y, p)
        axes[0].plot(fpr, tpr, color=color, label=f"{name} (AUC {roc_auc_score(y, p):.3f})")
        prec, rec, _ = precision_recall_curve(y, p)
        axes[1].plot(rec, prec, color=color, label=name)
    axes[0].plot([0, 1], [0, 1], ls="--", color=MUTED, lw=1, label="Random")
    axes[0].set(xlabel="False positive rate", ylabel="True positive rate", title="ROC curve")
    axes[1].axhline(y.mean(), ls="--", color=MUTED, lw=1, label=f"Base rate ({y.mean():.0%})")
    axes[1].set(xlabel="Recall", ylabel="Precision", title="Precision-recall curve", ylim=(0, 1.02))
    axes[0].legend(loc="lower right", fontsize=8.5)
    axes[1].legend(loc="upper right", fontsize=8.5)
    fig.savefig(FIG / "roc_pr_curves.png")
    plt.close(fig)


def confusion(y, p, thr, name):
    fig, ax = plt.subplots(figsize=(4.8, 4.2))
    cm = confusion_matrix(y, (p >= thr).astype(int))
    ConfusionMatrixDisplay(cm, display_labels=["Repaid on time", "Default"]).plot(
        ax=ax, cmap="Blues", colorbar=False, values_format=",")
    ax.grid(False)
    ax.set(title=f"{name}, threshold {thr:.2f}", xlabel="Predicted", ylabel="Actual")
    fig.savefig(FIG / "confusion_matrix.png")
    plt.close(fig)
    return cm


def profit_figures(test, p, thr):
    y, amt, due = test["default"], test["loanamount"], test["totaldue"]
    curve = profit_curve(y, p, amt, due)
    base = policy_profit(y, p, amt, due, 1.01)
    fig, ax = plt.subplots(figsize=(7.5, 4.2))
    ax.plot(curve["threshold"], curve["profit"] / 1e6, color=SERIES[0], label="Profit using the model")
    ax.axhline(base / 1e6, color=MUTED, ls="--", lw=1, label="Approve every loan")
    ax.axvline(thr, color=SERIES[1], lw=1.2)
    ax.text(thr + 0.01, ax.get_ylim()[0] + 0.5 * np.ptp(ax.get_ylim()), f"chosen\nthreshold {thr:.2f}",
            color=TEXT)
    ax.set(xlabel="Decline loans with predicted risk above...", ylabel="Profit on test loans (NGN millions)",
           title="Expected profit vs decision threshold (LGD 50%)")
    ax.legend(loc="upper left")
    fig.savefig(FIG / "profit_curve.png")
    plt.close(fig)

    rows = []
    for lgd in (0.25, 0.5, 0.75):
        c = profit_curve(y, p, amt, due, lgd)
        b = policy_profit(y, p, amt, due, 1.01, lgd)
        best = c.loc[c["profit"].idxmax()]
        at_thr = policy_profit(y, p, amt, due, thr, lgd)
        rows.append({"lgd": lgd, "approve_all_profit": b, "model_profit_at_chosen_threshold": at_thr,
                     "uplift_at_chosen_threshold": at_thr - b,
                     "best_threshold_for_this_lgd": best["threshold"], "best_profit": best["profit"],
                     "approval_rate_at_chosen_threshold": float((p < thr).mean())})
    return pd.DataFrame(rows)


def explain(model, X, name):
    sample = X.sample(min(1500, len(X)), random_state=0)
    if hasattr(model, "named_steps"):  # linear pipeline
        prep, clf = model.named_steps["prep"], model.named_steps["clf"]
        Z = prep.transform(sample)
        Z = Z.toarray() if hasattr(Z, "toarray") else Z
        names = [n.split("__", 1)[1] for n in prep.get_feature_names_out()]
        values = shap.LinearExplainer(clf, Z)(Z)
        values.feature_names = names
        values.data = Z
    else:
        values = shap.TreeExplainer(model)(sample)
        if values.values.ndim == 3:
            values = values[..., 1]
    plt.figure()
    shap.plots.beeswarm(values, max_display=15, show=False)
    plt.title(f"SHAP: what pushes default risk up or down ({name})", fontweight="bold")
    plt.savefig(FIG / "shap_beeswarm.png")
    plt.close("all")
    plt.figure()
    shap.plots.bar(values, max_display=15, show=False)
    plt.title("Mean |SHAP value| (global importance)", fontweight="bold")
    plt.savefig(FIG / "shap_importance.png")
    plt.close("all")
    names = values.feature_names
    return pd.Series(np.abs(values.values).mean(0), index=names).sort_values(ascending=False)


def group_audit(test, p, thr):
    d = test.assign(pred=(p >= thr).astype(int))
    d["age_band"] = pd.cut(d["age"], [0, 30, 40, 120], labels=["<30", "30-39", "40+"])
    d["region"] = np.where(d["has_demographics"] == 0, "Unknown",
                           np.where(d["in_lagos"] == 1, "Lagos", "Outside Lagos"))
    rows = []
    for col in ["age_band", "region"]:
        for g, s in d.groupby(col, observed=True):
            if len(s) < 30:
                continue
            rows.append({"attribute": col, "group": str(g), "n": len(s),
                         "default_rate": s["default"].mean(), "declined_rate": s["pred"].mean(),
                         "recall": s.loc[s["default"] == 1, "pred"].mean(),
                         "false_decline_rate": s.loc[s["default"] == 0, "pred"].mean()})
    return pd.DataFrame(rows)


def main():
    FIG.mkdir(parents=True, exist_ok=True)
    b = joblib.load(ROOT / "models" / "eval_bundle.joblib")
    best = joblib.load(ROOT / "models" / "best_model.joblib")
    X, y, test, name, thr = b["X_test"], b["y_test"], b["test_frame"], best["name"], best["threshold"]
    p = b["probas"][name]

    curves(y, b["probas"])
    cm = confusion(y, p, thr, name)
    money = profit_figures(test, p, thr)
    imp = explain(best["model"], X, name)
    audit = group_audit(test, p, thr)

    summary = {
        "confusion_matrix": dict(zip(["tn", "fp", "fn", "tp"], map(int, cm.ravel()))),
        "business_impact": money.round(4).to_dict(orient="records"),
        "top_features": imp.head(12).round(4).to_dict(),
        "group_audit": audit.round(4).to_dict(orient="records"),
    }
    (ROOT / "reports" / "evaluation_summary.json").write_text(json.dumps(summary, indent=2, default=float))
    print(json.dumps(summary, indent=2, default=float))


if __name__ == "__main__":
    main()
