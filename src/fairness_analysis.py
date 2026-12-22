"""
fairness_analysis.py - does the screening model work equally well across age and sex groups?

For each group (on the held-out test set) we report, for the Stage-1 decision of the final
two-stage system (abnormal = positive):
  precision, recall, false-positive rate (healthy patients wrongly flagged),
  false-negative rate (sick patients missed), selection rate (share flagged),
  and each metric's difference from the overall value.
Groups with few abnormal patients have wide uncertainty, so group sizes are always shown and
a bootstrap 95 % interval is given for recall.
"""
import numpy as np
import pandas as pd

import config
from src import plotting as P
from src.feature_engineering import age_group_labels


def _rates(t, p):
    t, p = np.asarray(t), np.asarray(p)
    tp, fp = int(((t == 1) & (p == 1)).sum()), int(((t == 0) & (p == 1)).sum())
    fn, tn = int(((t == 1) & (p == 0)).sum()), int(((t == 0) & (p == 0)).sum())
    return {"precision": tp / (tp + fp) if tp + fp else np.nan, "recall": tp / (tp + fn) if tp + fn else np.nan,
            "false_positive_rate": fp / (fp + tn) if fp + tn else np.nan,
            "false_negative_rate": fn / (fn + tp) if fn + tp else np.nan,
            "selection_rate": (tp + fp) / len(t) if len(t) else np.nan}


def _recall_ci(t, p, n=500, seed=config.SEED):
    rng = np.random.RandomState(seed)
    pos = np.where(np.asarray(t) == 1)[0]
    if len(pos) < 2:
        return np.nan, np.nan
    p = np.asarray(p)
    vals = [p[rng.choice(pos, len(pos))].mean() for _ in range(n)]
    return tuple(np.percentile(vals, [2.5, 97.5]))


def fairness_table(X_test, y_true_binary, y_pred_binary):
    groups = {"sex": X_test["sex"].map({"F": "female", "M": "male"}).fillna("unknown"),
              "age_group": age_group_labels(X_test["age"])}
    overall = _rates(y_true_binary, y_pred_binary)
    rows = [{"attribute": "overall", "group": "all", "patients": len(y_true_binary),
             "abnormal": int(np.sum(y_true_binary)), **overall, "recall_ci_low": np.nan, "recall_ci_high": np.nan}]
    for attr, g in groups.items():
        for name in sorted(g.unique()):
            m = (g == name).values
            t, p = np.asarray(y_true_binary)[m], np.asarray(y_pred_binary)[m]
            lo, hi = _recall_ci(t, p)
            rows.append({"attribute": attr, "group": name, "patients": int(m.sum()), "abnormal": int(t.sum()),
                         **_rates(t, p), "recall_ci_low": lo, "recall_ci_high": hi})
    df = pd.DataFrame(rows)
    for k in ["precision", "recall", "false_positive_rate", "false_negative_rate", "selection_rate"]:
        df[f"{k}_diff_vs_overall"] = df[k] - overall[k]
    return df


def fairness_figure(df):
    import matplotlib.pyplot as plt
    d = df[df.attribute != "overall"].reset_index(drop=True)
    labels = [f"{a}: {g}  (n={n}, abn={k})" for a, g, n, k in zip(d.attribute, d.group, d.patients, d.abnormal)]
    fig, axes = plt.subplots(1, 3, figsize=(15, 0.42 * len(d) + 1.6), sharey=True)
    for ax, (m, col) in zip(axes, [("recall", P.BLUE), ("precision", P.ORANGE), ("false_positive_rate", P.AQUA)]):
        ax.barh(range(len(d)), d[m], color=col, height=0.6)
        if m == "recall":
            err = np.vstack([d[m] - d.recall_ci_low, d.recall_ci_high - d[m]]).clip(min=0)
            ax.errorbar(d[m], range(len(d)), xerr=np.nan_to_num(err), fmt="none", ecolor=P.INK2, lw=1, capsize=3)
        ov = df.loc[df.attribute == "overall", m].iloc[0]
        ax.axvline(ov, color=P.INK2, ls="--", lw=1)
        ax.text(ov, len(d) - 0.4, f" overall {ov:.2f}", color=P.INK2, fontsize=8)
        ax.set_title(m.replace("_", " "))
        ax.set_xlim(0, 1.05)
        ax.grid(axis="y", visible=False)
    axes[0].set_yticks(range(len(d)), labels)
    axes[0].invert_yaxis()
    fig.suptitle("Screening performance by group (held-out test set; recall with 95% bootstrap CI)", fontweight="bold")
    fig.tight_layout()
    return P.save(fig, "fairness", "fairness_by_group")
