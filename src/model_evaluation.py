"""
model_evaluation.py - metrics and evaluation plots.

Binary (Stage 1, positive class = Abnormal) and multiclass (Stage 2, flat, end-to-end)
metrics are computed from (true labels, predicted labels, continuous scores).
Multiclass ROC-AUC and PR-AUC use one-vs-rest per class, then a macro average, so every
class counts equally. Because AUC only depends on the ORDER of scores, this works for
probabilities and for SVM decision values alike.
"""
import numpy as np
import pandas as pd
from sklearn.metrics import (accuracy_score, average_precision_score, balanced_accuracy_score, brier_score_loss,
                             classification_report, confusion_matrix, f1_score, matthews_corrcoef,
                             precision_recall_curve, precision_score, recall_score, roc_auc_score, roc_curve)

import config
from src import plotting as P

BINARY_METRICS = ["accuracy", "precision", "recall", "f1", "macro_f1", "weighted_f1", "roc_auc", "pr_auc",
                  "balanced_accuracy", "mcc"]
MULTI_METRICS = ["accuracy", "macro_precision", "macro_recall", "macro_f1", "weighted_f1", "roc_auc_ovr",
                 "pr_auc_ovr", "balanced_accuracy", "mcc"]


def binary_metrics(y, pred, score=None) -> dict:
    y, pred = np.asarray(y), np.asarray(pred)
    m = {"accuracy": accuracy_score(y, pred), "precision": precision_score(y, pred, zero_division=0),
         "recall": recall_score(y, pred, zero_division=0), "f1": f1_score(y, pred, zero_division=0),
         "macro_f1": f1_score(y, pred, average="macro", zero_division=0),
         "weighted_f1": f1_score(y, pred, average="weighted", zero_division=0),
         "balanced_accuracy": balanced_accuracy_score(y, pred), "mcc": matthews_corrcoef(y, pred)}
    if score is not None:
        score = np.asarray(score)
        score = score[:, 1] if score.ndim == 2 else score
        m["roc_auc"] = roc_auc_score(y, score)
        m["pr_auc"] = average_precision_score(y, score)
    return m


def multiclass_metrics(y, pred, scores=None, n_classes=None) -> dict:
    y, pred = np.asarray(y), np.asarray(pred)
    n_classes = n_classes or int(max(y.max(), pred.max()) + 1)
    labels = list(range(n_classes))
    m = {"accuracy": accuracy_score(y, pred),
         "macro_precision": precision_score(y, pred, average="macro", labels=labels, zero_division=0),
         "macro_recall": recall_score(y, pred, average="macro", labels=labels, zero_division=0),
         "macro_f1": f1_score(y, pred, average="macro", labels=labels, zero_division=0),
         "weighted_f1": f1_score(y, pred, average="weighted", labels=labels, zero_division=0),
         "balanced_accuracy": balanced_accuracy_score(y, pred), "mcc": matthews_corrcoef(y, pred)}
    if scores is not None:
        S = np.asarray(scores)
        present = [k for k in labels if 0 < (y == k).sum() < len(y)]
        m["roc_auc_ovr"] = float(np.mean([roc_auc_score(y == k, S[:, k]) for k in present]))
        m["pr_auc_ovr"] = float(np.mean([average_precision_score(y == k, S[:, k]) for k in present]))
    return m


def metrics_for(task, y, pred, scores=None):
    return binary_metrics(y, pred, scores) if task == "stage1" else multiclass_metrics(
        y, pred, scores, n_classes={"stage2": 3, "flat": 4}[task])


def class_names(task):
    return {"stage1": config.STAGE1_NAMES, "stage2": config.STAGE2_NAMES, "flat": config.CLASS_NAMES}[task]


def report_text(y, pred, task) -> str:
    names = class_names(task)
    return classification_report(y, pred, labels=range(len(names)), target_names=names, digits=3, zero_division=0)


def expected_calibration_error(y, prob, n_bins=10) -> float:
    """Average |predicted probability - observed rate| over equal-width bins, weighted by bin size."""
    y, prob = np.asarray(y), np.clip(np.asarray(prob), 0, 1)
    bins = np.minimum((prob * n_bins).astype(int), n_bins - 1)
    return float(sum((bins == b).mean() * abs(prob[bins == b].mean() - y[bins == b].mean())
                     for b in range(n_bins) if (bins == b).any()))


def bootstrap_ci(y, pred, fn, n=config.N_BOOTSTRAP, seed=config.SEED):
    rng = np.random.RandomState(seed)
    y, pred = np.asarray(y), np.asarray(pred)
    vals = []
    for _ in range(n):
        i = rng.randint(0, len(y), len(y))
        vals.append(fn(y[i], pred[i]))
    return np.percentile(vals, [2.5, 97.5])


def mcnemar(y, pred_a, pred_b):
    """Exact McNemar test on the patients where exactly one of the two models is right."""
    from scipy.stats import binomtest
    a, b = np.asarray(pred_a) == np.asarray(y), np.asarray(pred_b) == np.asarray(y)
    only_a, only_b = int((a & ~b).sum()), int((~a & b).sum())
    p = binomtest(only_a, only_a + only_b, 0.5).pvalue if only_a + only_b else 1.0
    return only_a, only_b, p


# ============================================================================= plots
def plot_model_bars(df, metric, title, folder, name, std_col=None, best=None, xlabel=None):
    import matplotlib.pyplot as plt
    d = df.sort_values(metric)
    fig, ax = plt.subplots(figsize=(7.5, 0.38 * len(d) + 1.2))
    colors = [P.BLUE if (best is not None and i == best) else P.LIGHT_BLUE for i in d.index]
    xerr = d[std_col] if std_col and std_col in d else None
    ax.barh([P.pretty(i) for i in d.index], d[metric], xerr=xerr, color=colors, height=0.62,
            error_kw=dict(ecolor=P.INK2, lw=1, capsize=3))
    errs = d[std_col].values if xerr is not None else np.zeros(len(d))
    for i, (v, e) in enumerate(zip(d[metric], errs)):
        ax.text(v + e + 0.006, i, f"{v:.3f}", va="center", color=P.INK2, fontsize=9)
    lo = max(0.0, min(d[metric].min() - 0.08, 0.9))
    ax.set_xlim(lo, min(1.07, d[metric].max() + errs.max() + 0.06))
    ax.set_xlabel(xlabel or metric)
    ax.set_title(title)
    ax.grid(axis="y", visible=False)
    return P.save(fig, folder, name)


def plot_confusion_grid(results: dict, task, folder, name, title):
    """results: {model_key: (y_true, y_pred)} - one small confusion matrix per model, row-normalised colours."""
    import matplotlib.pyplot as plt
    names = class_names(task)
    keys = list(results)
    ncol = 5
    nrow = int(np.ceil(len(keys) / ncol))
    size = 2.6 if len(names) <= 2 else 3.0
    fig, axes = plt.subplots(nrow, ncol, figsize=(ncol * size, nrow * size + 0.4))
    for ax, k in zip(np.ravel(axes), keys):
        y, p = results[k]
        cm = confusion_matrix(y, p, labels=range(len(names)))
        norm = cm / cm.sum(axis=1, keepdims=True).clip(min=1)
        ax.imshow(norm, cmap=P.SEQ_CMAP, vmin=0, vmax=1)
        for i in range(len(names)):
            for j in range(len(names)):
                ax.text(j, i, cm[i, j], ha="center", va="center", fontsize=8,
                        color="white" if norm[i, j] > 0.6 else P.INK)
        short = [n[:5] for n in names]
        ax.set_xticks(range(len(names)), short, fontsize=7, rotation=30)
        ax.set_yticks(range(len(names)), short, fontsize=7)
        ax.set_title(P.pretty(k), fontsize=9)
        ax.grid(False)
    for ax in np.ravel(axes)[len(keys):]:
        ax.axis("off")
    fig.suptitle(title + "  (rows = true class, columns = predicted)", fontweight="bold")
    fig.tight_layout()
    return P.save(fig, folder, name)


def plot_single_confusion(y, pred, task, folder, name, title):
    import matplotlib.pyplot as plt
    names = class_names(task)
    cm = confusion_matrix(y, pred, labels=range(len(names)))
    norm = cm / cm.sum(axis=1, keepdims=True).clip(min=1)
    fig, ax = plt.subplots(figsize=(1.3 * len(names) + 1.8, 1.1 * len(names) + 1.4))
    ax.imshow(norm, cmap=P.SEQ_CMAP, vmin=0, vmax=1)
    for i in range(len(names)):
        for j in range(len(names)):
            ax.text(j, i, f"{cm[i, j]}\n{norm[i, j]:.0%}", ha="center", va="center", fontsize=9,
                    color="white" if norm[i, j] > 0.6 else P.INK)
    ax.set_xticks(range(len(names)), names, rotation=20)
    ax.set_yticks(range(len(names)), names)
    ax.set_xlabel("predicted")
    ax.set_ylabel("true")
    ax.set_title(title)
    ax.grid(False)
    return P.save(fig, folder, name)


def plot_roc_pr(curves: dict, folder, name, title, highlight=None):
    """curves: {model_key: (y_true_binary, score)} - ROC and PR side by side, one line per model."""
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.4))
    for k, (y, s) in curves.items():
        hl = k == highlight
        kw = dict(lw=2.4 if hl else 1.1, alpha=1 if hl else 0.75, color=P.ORANGE if hl else None,
                  label=f"{P.pretty(k)}")
        fpr, tpr, _ = roc_curve(y, s)
        axes[0].plot(fpr, tpr, **kw)
        pr, rc, _ = precision_recall_curve(y, s)
        axes[1].plot(rc, pr, **kw)
    axes[0].plot([0, 1], [0, 1], "--", color=P.MUTED, lw=1)
    axes[0].set_xlabel("false-positive rate")
    axes[0].set_ylabel("true-positive rate (recall)")
    axes[0].set_title("ROC curves")
    base = np.mean(next(iter(curves.values()))[0])
    axes[1].axhline(base, ls="--", color=P.MUTED, lw=1)
    axes[1].set_xlabel("recall")
    axes[1].set_ylabel("precision")
    axes[1].set_title("Precision-recall curves")
    axes[1].set_ylim(max(0, base - 0.05), 1.02)
    axes[1].legend(fontsize=7.5, loc="lower left", ncol=2)
    fig.suptitle(title, fontweight="bold")
    fig.tight_layout()
    return P.save(fig, folder, name)


def plot_cv_folds(fold_scores: pd.DataFrame, metric, folder, name, title):
    """Box of per-fold scores per model: shows stability, not just the mean."""
    import matplotlib.pyplot as plt
    order = fold_scores.groupby("model")[metric].mean().sort_values().index
    fig, ax = plt.subplots(figsize=(8, 0.4 * len(order) + 1.2))
    data = [fold_scores.loc[fold_scores.model == m, metric] for m in order]
    bp = ax.boxplot(data, vert=False, patch_artist=True, widths=0.55, medianprops=dict(color=P.INK))
    for b in bp["boxes"]:
        b.set_facecolor(P.LIGHT_BLUE)
        b.set_edgecolor(P.BLUE)
    for i, d in enumerate(data, start=1):
        ax.plot(d, np.full(len(d), i), "o", ms=4, color=P.BLUE, alpha=0.8)
    ax.set_yticks(range(1, len(order) + 1), [P.pretty(m) for m in order])
    ax.set_xlabel(f"{metric} per CV fold")
    ax.set_title(title)
    ax.grid(axis="y", visible=False)
    return P.save(fig, folder, name)
