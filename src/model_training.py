"""
model_training.py - leakage-free cross-validation for any (algorithm, preprocessing) pair.

How one CV evaluation works, fold by fold:
  1. split the TRAINING set into K stratified folds (the test set is never passed in here);
  2. fit the preprocessing pipeline on the K-1 training folds only (fit_transform), then
     transform the held-out fold with what was learned;
  3. apply SMOTE (if chosen) to the transformed training folds only;
  4. fit the model, time it, score the held-out fold, time that too.
This is exactly what an imblearn Pipeline does inside cross_validate. We run the steps
ourselves so the fitted preprocessing of each fold can be CACHED and reused by all ten
algorithms and every Optuna trial (it does not depend on the model), which makes the
experiments ~10x faster without changing a single number.
"""
import time
import warnings
from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from imblearn.over_sampling import SMOTE
from sklearn.base import clone
from sklearn.exceptions import ConvergenceWarning
from sklearn.model_selection import StratifiedKFold

import config
from src.model_definitions import SPECS, scores_for
from src.model_evaluation import metrics_for
from src.preprocessing import PrepConfig, make_preprocessor

warnings.filterwarnings("ignore", category=ConvergenceWarning)
warnings.filterwarnings("ignore", message=".*does not have valid feature names.*")


def make_folds(y, n_folds=config.N_FOLDS, seed=config.SEED):
    return list(StratifiedKFold(n_folds, shuffle=True, random_state=seed).split(np.zeros(len(y)), y))


@dataclass
class FoldCache:
    """Fitted-preprocessing results per (dataset, preprocessing config, fold split)."""
    store: dict = field(default_factory=dict)

    def get(self, data_key, X, y, cfg: PrepConfig, folds, folds_key):
        key = (data_key, cfg.key(), folds_key)
        if key not in self.store:
            out = []
            for tr, va in folds:
                t = time.time()
                pre = make_preprocessor(cfg)
                Xtr = pre.fit_transform(X.iloc[tr], y.iloc[tr])
                Xva = pre.transform(X.iloc[va])
                out.append((Xtr, y.iloc[tr].values, Xva, y.iloc[va].values, va, time.time() - t))
            self.store[key] = out
        return self.store[key]


CACHE = FoldCache()


def resolve_prep(spec_key, cfg: PrepConfig) -> PrepConfig:
    """Apply the missing-value rule: blanks stay blank only for algorithms that can read them
    (config.READS_BLANKS) and never before SMOTE; everything else falls back to mean filling."""
    if cfg.imputer == "none" and (spec_key not in config.READS_BLANKS or cfg.imbalance == "smote"):
        return cfg.with_(imputer=config.FALLBACK_IMPUTER)
    return cfg


def prep_for(spec_key, profiles: dict) -> PrepConfig:
    """profiles = {'scaled': PrepConfig, 'tree': PrepConfig}; each algorithm uses its profile,
    adjusted by the missing-value rule (resolve_prep)."""
    return resolve_prep(spec_key, profiles["scaled" if SPECS[spec_key].needs_scaling else "tree"])


def cv_evaluate(spec_key, X, y, task, cfg: PrepConfig, params=None, folds=None, folds_key="default",
                data_key=None, keep_oof=True):
    """Cross-validate one algorithm. Returns dict with per-fold metrics, means, stds, timings and OOF."""
    spec = SPECS[spec_key]
    cfg = resolve_prep(spec_key, cfg)
    n_classes = int(y.nunique())
    folds = folds or make_folds(y)
    data_key = data_key or task
    cached = CACHE.get(data_key, X, y, cfg, folds, folds_key)
    oof_pred = np.zeros(len(y), dtype=int)
    oof_score, is_proba = None, None
    fold_rows = []
    for i, (Xtr, ytr, Xva, yva, va, prep_s) in enumerate(cached):
        if cfg.imbalance == "smote":
            Xtr, ytr = SMOTE(random_state=config.SEED).fit_resample(Xtr, ytr)
        model = spec.build(params, n_classes=n_classes, balance=cfg.imbalance == "class_weight")
        t0 = time.time()
        model.fit(Xtr, ytr)
        fit_s = time.time() - t0
        t0 = time.time()
        pred = np.asarray(model.predict(Xva)).astype(int)
        score, is_proba = scores_for(model, Xva)
        pred_s = time.time() - t0
        if oof_score is None:
            oof_score = np.zeros((len(y),) + score.shape[1:])
        oof_pred[va], oof_score[va] = pred, score
        m = metrics_for(task, yva, pred, score)
        m.update({"fold": i, "fit_seconds": fit_s, "predict_ms_per_1k": pred_s / len(va) * 1e6,
                  "prep_seconds": prep_s})
        fold_rows.append(m)
    folds_df = pd.DataFrame(fold_rows)
    metric_cols = [c for c in folds_df.columns if c not in ("fold",)]
    out = {"model": spec_key, "folds": folds_df,
           "mean": folds_df[metric_cols].mean().to_dict(), "std": folds_df[metric_cols].std(ddof=0).to_dict(),
           "scores_are_probabilities": bool(is_proba)}
    if keep_oof:
        out["oof_pred"], out["oof_score"] = oof_pred, oof_score
    return out


def summary_row(res, primary):
    row = {"model": res["model"]}
    for k, v in res["mean"].items():
        row[k] = v
    row[f"{primary}_std"] = res["std"][primary]
    return row


def evaluate_all(X, y, task, profiles, params_by_model=None, folds=None, folds_key="default", data_key=None,
                 primary=None, verbose=True):
    """CV every one of the 10 algorithms. Returns (summary DataFrame, dict of full results)."""
    params_by_model = params_by_model or {}
    primary = primary or {"stage1": config.STAGE1_PRIMARY, "stage2": config.STAGE2_PRIMARY,
                          "flat": config.FLAT_PRIMARY}[task]
    results, rows = {}, []
    for key in config.ALGORITHMS:
        t = time.time()
        r = cv_evaluate(key, X, y, task, prep_for(key, profiles), params_by_model.get(key), folds, folds_key, data_key)
        results[key] = r
        rows.append(summary_row(r, primary))
        if verbose:
            print(f"    {key:<20} {primary} {r['mean'][primary]:.4f} ± {r['std'][primary]:.4f}  ({time.time() - t:.0f}s)",
                  flush=True)
    summary = pd.DataFrame(rows).set_index("model").sort_values(primary, ascending=False)
    return summary, results


def fit_final(spec_key, X, y, cfg: PrepConfig, params=None, need_proba=False):
    """Fit preprocessing + (SMOTE) + model on the full training data, as one saved Pipeline."""
    from src.preprocessing import make_full_pipeline
    spec = SPECS[spec_key]
    cfg = resolve_prep(spec_key, cfg)
    est = spec.build(params, n_classes=int(y.nunique()), balance=cfg.imbalance == "class_weight")
    if need_proba and not hasattr(est, "predict_proba"):
        from sklearn.calibration import CalibratedClassifierCV
        est = CalibratedClassifierCV(est, method="sigmoid", cv=5, ensemble=False)  # SVM: Platt-scaled probabilities
    pipe = make_full_pipeline(cfg, est)
    t0 = time.time()
    pipe.fit(X, y)
    return pipe, time.time() - t0


def clone_pipeline(pipe):
    return clone(pipe)
