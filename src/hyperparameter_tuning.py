"""
hyperparameter_tuning.py - Optuna (TPE, Bayesian optimisation) for the ten algorithms.

Strategy (computational budget stated up front):
  1. Every algorithm gets EXPLORE_TRIALS trials. This is the algorithm-specific
     hyper-parameter study (e.g. K and distance metric for KNN, depth and pruning for the
     Decision Tree, kernel / C / gamma for SVM).
  2. The TOP_K_TUNE most promising algorithms (by their untuned baseline CV score) get
     EXTRA_TRIALS more trials in the same study.
  3. Objective = mean CV score on the TRAINING folds (Stage 1: PR-AUC; Stage 2 and flat:
     macro-F1). The test set is never touched.
Because the best trial is chosen on the same folds it was scored on, its score is slightly
optimistic; train.py therefore re-scores every tuned model on a FRESH fold split.
"""
import time

import optuna
import pandas as pd

import config
from src.model_definitions import SPECS
from src.model_training import cv_evaluate

optuna.logging.set_verbosity(optuna.logging.WARNING)


def make_study(task, key):
    return optuna.create_study(direction="maximize", study_name=f"{task}_{key}",
                               sampler=optuna.samplers.TPESampler(seed=config.SEED))


def tune(key, X, y, task, cfg, folds, n_trials, study=None, metric=None):
    spec = SPECS[key]
    metric = metric or {"stage1": config.STAGE1_PRIMARY, "stage2": config.STAGE2_PRIMARY,
                        "flat": config.FLAT_PRIMARY}[task]
    study = study or make_study(task, key)

    def objective(trial):
        params = spec.space(trial)
        r = cv_evaluate(key, X, y, task, cfg, params=params, folds=folds, folds_key="default", keep_oof=False)
        trial.set_user_attr("std", r["std"][metric])
        trial.set_user_attr("fit_seconds", r["mean"]["fit_seconds"])
        trial.set_user_attr("params", params)
        return r["mean"][metric]

    t = time.time()
    study.optimize(objective, n_trials=n_trials, catch=(ValueError,))
    return study, time.time() - t


def best_params(study):
    """The built parameter dict of the best trial (includes derived options such as solver/l1)."""
    return dict(study.best_trial.user_attrs["params"])


def history_frame(study, task, key):
    rows = []
    for t in study.trials:
        if t.value is None:
            continue
        rows.append({"task": task, "model": key, "trial": t.number, "value": t.value,
                     "std": t.user_attrs.get("std"), "fit_seconds": t.user_attrs.get("fit_seconds"),
                     "params": str(t.user_attrs.get("params"))})
    df = pd.DataFrame(rows)
    df["best_so_far"] = df["value"].cummax()
    return df
