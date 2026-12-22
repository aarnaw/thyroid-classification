"""
calibration.py - turn Stage-1 scores into honest probabilities and choose the decision threshold.

Inputs are OUT-OF-FOLD (OOF) scores of the training set: each patient was scored by a model
that never saw that patient. Nothing here uses the test set.

1. Calibration methods compared: none (if the scores are already probabilities),
   sigmoid / Platt scaling, isotonic regression. To compare them fairly, each calibrator is
   itself cross-fitted on the OOF scores (fit on 4/5, evaluate on 1/5), scored with the
   Brier score, log-loss and expected calibration error (ECE). The method with the lowest ECE
   is selected (ECE measures exactly what calibration should fix: risk vs observed rate).
2. Threshold rule: among thresholds whose precision >= PRECISION_TARGET, take the one with
   the HIGHEST RECALL (catch as many sick patients as possible while keeping at least 85 % of
   alarms real). If no threshold reaches the target, fall back to the best-F1 threshold and say so.
"""
import numpy as np
import pandas as pd
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import brier_score_loss, log_loss, precision_recall_curve
from sklearn.model_selection import StratifiedKFold

import config
from src.model_evaluation import expected_calibration_error


class Calibrator:
    """Monotone map from a raw model score to a probability ('none', 'sigmoid' or 'isotonic')."""

    def __init__(self, method="isotonic"):
        self.method = method

    def fit(self, score, y):
        score = np.asarray(score, dtype=float)
        if self.method == "isotonic":
            self.model_ = IsotonicRegression(out_of_bounds="clip", y_min=0, y_max=1).fit(score, y)
        elif self.method == "sigmoid":
            self.model_ = LogisticRegression(C=1e6, max_iter=1000).fit(score.reshape(-1, 1), y)
        return self

    def predict(self, score):
        score = np.asarray(score, dtype=float)
        if self.method == "isotonic":
            return self.model_.predict(score)
        if self.method == "sigmoid":
            return self.model_.predict_proba(score.reshape(-1, 1))[:, 1]
        return np.clip(score, 0, 1)


def compare_calibrators(oof_score, y, scores_are_probabilities, seed=config.SEED):
    y = np.asarray(y)
    methods = (["none"] if scores_are_probabilities else []) + ["sigmoid", "isotonic"]
    rows, cross = [], {}
    for m in methods:
        cal = np.zeros(len(y))
        for tr, va in StratifiedKFold(5, shuffle=True, random_state=seed).split(oof_score.reshape(-1, 1), y):
            cal[va] = Calibrator(m).fit(oof_score[tr], y[tr]).predict(oof_score[va])
        cross[m] = cal
        rows.append({"method": m, "brier": brier_score_loss(y, cal),
                     "log_loss": log_loss(y, np.clip(cal, 1e-6, 1 - 1e-6)),
                     "ece": expected_calibration_error(y, cal)})
    tbl = pd.DataFrame(rows).set_index("method")
    return tbl, cross


def choose_threshold(y, prob, target=config.PRECISION_TARGET):
    prec, rec, thr = precision_recall_curve(y, prob)
    prec, rec = prec[:-1], rec[:-1]               # the last point has no threshold
    ok = np.where(prec >= target)[0]
    if len(ok):
        i = ok[np.argmax(rec[ok])]
        rule = f"max recall subject to precision >= {target:.2f}"
    else:
        f1 = 2 * prec * rec / (prec + rec + 1e-12)
        i = int(np.argmax(f1))
        rule = f"precision target {target:.2f} unreachable -> best-F1 threshold"
    return {"threshold": float(thr[i]), "precision": float(prec[i]), "recall": float(rec[i]), "rule": rule}


def reliability_figure(y, curves: dict, chosen: dict, prec_rec_prob, folder="calibration", name="calibration_threshold"):
    import matplotlib.pyplot as plt
    from sklearn.calibration import calibration_curve
    from src import plotting as P
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.2))
    colors = {"none": P.ORANGE, "sigmoid": P.AQUA, "isotonic": P.BLUE}
    for m, p in curves.items():
        fy, fx = calibration_curve(y, np.clip(p, 0, 1), n_bins=10, strategy="quantile")
        axes[0].plot(fx, fy, "o-", ms=4, color=colors[m], label={"none": "raw model probability"}.get(m, m))
    axes[0].plot([0, 1], [0, 1], "--", color=P.INK2, lw=1, label="perfectly calibrated")
    axes[0].set_xlabel("predicted probability of 'Abnormal'")
    axes[0].set_ylabel("observed fraction abnormal")
    axes[0].set_title("Reliability diagram (out-of-fold, cross-fitted)")
    axes[0].legend()
    prec, rec, _ = precision_recall_curve(y, prec_rec_prob)
    axes[1].plot(rec, prec, color=P.BLUE)
    axes[1].axhline(config.PRECISION_TARGET, color=P.INK2, ls="--", lw=1)
    axes[1].text(0.02, config.PRECISION_TARGET + 0.012, f"precision target {config.PRECISION_TARGET:.2f}", color=P.INK2)
    axes[1].plot(chosen["recall"], chosen["precision"], "o", ms=9, color=P.ORANGE, markeredgecolor=P.SURFACE,
                 markeredgewidth=2)
    axes[1].annotate(f"threshold {chosen['threshold']:.3f}\nrecall {chosen['recall']:.3f}\nprecision {chosen['precision']:.3f}",
                     (chosen["recall"], chosen["precision"]), xytext=(-140, -70), textcoords="offset points",
                     arrowprops=dict(arrowstyle="-", color=P.INK2))
    axes[1].set_xlabel("recall (abnormal patients caught)")
    axes[1].set_ylabel("precision (alarms that are real)")
    axes[1].set_ylim(0.3, 1.02)
    axes[1].set_title("Threshold selection on out-of-fold training predictions")
    fig.tight_layout()
    return P.save(fig, folder, name)
