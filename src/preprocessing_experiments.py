"""
preprocessing_experiments.py - compare preprocessing techniques with cross-validation
instead of applying everything blindly.

Design
------
* Two preprocessing PROFILES, because algorithms differ in what they need:
    scaled profile : Logistic Regression, KNN, SVM, Gaussian NB  (distance / margin / linear / Gaussian)
    tree profile   : Decision Tree, Random Forest, Extra Trees, AdaBoost, XGBoost, LightGBM
* Each profile is judged on two representative algorithms (scaled: Logistic Regression + KNN;
  tree: LightGBM + Random Forest) so a decision does not hinge on one model's quirks.
* One factor at a time (OFAT): every option is compared against the SAME simple starting
  configuration, so the order in which factors are tested does not matter.
* Decision rule (Occam's razor): take the simplest option whose score is within one fold
  standard deviation of the best option. Small differences are usually noise.
* At the end the winners are combined and the combination is re-checked against the start.

All numbers come from stratified K-fold CV on the TRAINING set; preprocessing is re-fitted
inside every fold (see model_training.py).
"""
import json
import time

import numpy as np
import pandas as pd

import config
from src import plotting as P
from src.model_training import cv_evaluate, make_folds
from src.preprocessing import PrepConfig

REPS = {"scaled": ["logistic_regression", "knn"], "tree": ["lightgbm", "random_forest"]}
START = {"scaled": PrepConfig(imputer="median", scaler="standard"),
         "tree": PrepConfig(imputer="none", scaler="none")}       # tree models: blanks stay blank (project rule)

# (factor, PrepConfig field, options ordered SIMPLEST FIRST, profiles it applies to, decided by)
FACTORS = [
    ("imputation", "imputer", ["mean", "median", "knn", "iterative"], ["scaled"], "evidence"),
    ("imputation", "imputer", ["none", "mean", "median", "knn", "iterative"], ["tree"], "principle"),
    ("missing_indicators", "missing_indicators", [False, True], ["scaled", "tree"], "principle"),
    ("fti_recompute", "recompute_fti", [False, True], ["scaled", "tree"], "principle"),
    ("feature_engineering", "engineer", [False, True], ["scaled", "tree"], "principle"),
    ("scaling", "scaler", ["standard", "minmax", "robust"], ["scaled"], "evidence"),
    ("scaling_trees", "scaler", ["none", "standard"], ["tree"], "evidence"),
    ("outliers", "outliers", ["none", "iqr_clip", "winsorize"], ["scaled", "tree"], "evidence"),
    ("transform", "transform", ["none", "log", "yeo-johnson"], ["scaled", "tree"], "evidence"),
    ("feature_selection", "selection", ["none", "mutual_info", "anova", "chi2", "rfe", "l1", "rf_importance",
                                        "consensus"], ["scaled", "tree"], "evidence"),
]
# Fixed by principle / the project brief (the experiment is still run and reported as an ablation):
#   imputer (tree)     - never invent lab values when the model can read blanks ("none"); the four filling
#                        methods are still compared. The scaled models cannot read blanks, so for them the
#                        filling method is chosen by evidence. (AdaBoost is in the tree profile but cannot
#                        read blanks either: model_training.resolve_prep gives it mean filling.)
#   recompute_fti      - FTI = TT4 / T4U is an exact formula, better than any statistical guess
#   engineer           - the brief requires the clinical reference features
#   missing_indicators - the brief requires keeping "test was not ordered" information
PRINCIPLE_VALUE = {"imputer": "none", "recompute_fti": True, "engineer": True, "missing_indicators": True}
IMBALANCE_OPTIONS = ["none", "class_weight", "smote"]


def _score_option(X, y, task, cfg, profile, metric, folds):
    rows = []
    for m in REPS[profile]:
        r = cv_evaluate(m, X, y, task, cfg, folds=folds, folds_key="prep", keep_oof=False)
        rows.append({"model": m, **{k: r["mean"][k] for k in r["mean"]}, f"{metric}_std": r["std"][metric]})
    return rows


def pick_simplest(table: pd.DataFrame, options, metric):
    """table indexed by option with columns metric (mean over reps) and metric_std."""
    best = table[metric].idxmax()
    bar = table.loc[best, metric] - table.loc[best, f"{metric}_std"]
    for opt in options:
        if table.loc[opt, metric] >= bar:
            return opt, best
    return best, best


def run(X_train, y_train4, verbose=True):
    """Run every experiment. Returns (results DataFrame, decisions DataFrame, final profiles dict)."""
    s1 = (y_train4 > 0).astype(int)
    abn = y_train4 > 0
    X2, y2 = X_train[abn], (y_train4[abn] - 1)
    data = {"stage1": (X_train, s1, config.STAGE1_PRIMARY), "stage2": (X2, y2, config.STAGE2_PRIMARY),
            "flat": (X_train, y_train4, config.FLAT_PRIMARY)}
    folds = {t: make_folds(d[1]) for t, d in data.items()}
    results, decisions = [], []
    final = {p: START[p] for p in START}

    # ---- 1. preprocessing factors, judged on Stage 1 (the screening decision) ---------------------
    X, y, metric = data["stage1"]
    for factor, field, options, profiles, rule in FACTORS:
        for profile in profiles:
            t = time.time()
            per_opt = []
            for opt in options:
                cfg = START[profile].with_(**{field: opt})
                for row in _score_option(X, y, "stage1", cfg, profile, metric, folds["stage1"]):
                    results.append({"task": "stage1", "factor": factor, "profile": profile, "option": str(opt), **row})
                    per_opt.append({"option": opt, **row})
            tbl = pd.DataFrame(per_opt).groupby("option", sort=False)[[metric, f"{metric}_std", "recall",
                                                                         "precision", "fit_seconds"]].mean()
            if rule == "principle":
                choice, best = PRINCIPLE_VALUE[field], tbl[metric].idxmax()
            else:
                choice, best = pick_simplest(tbl, options, metric)
            final[profile] = final[profile].with_(**{field: choice})
            decisions.append({"task": "stage1", "factor": factor, "profile": profile, "chosen": str(choice),
                              "best_mean": str(best), "rule": "simplest within 1 std" if rule == "evidence"
                              else "fixed by requirement/principle (ablation reported)",
                              "chosen_score": round(tbl.loc[choice, metric], 4),
                              "best_score": round(tbl.loc[best, metric], 4),
                              "noise_band(1 std)": round(tbl.loc[best, f"{metric}_std"], 4)})
            if verbose:
                print(f"  [{factor:<19} {profile:<6}] " + "  ".join(f"{o}={tbl.loc[o, metric]:.4f}" for o in options)
                      + f"  -> {choice}  ({time.time() - t:.0f}s)", flush=True)

    # ---- 2. class imbalance, decided separately for each task -------------------------------------
    for task in ["stage1", "stage2", "flat"]:
        X, y, metric = data[task]
        for profile in ["scaled", "tree"]:
            per_opt = []
            for opt in IMBALANCE_OPTIONS:
                cfg = final[profile].with_(imbalance=opt)
                for row in _score_option(X, y, task, cfg, profile, metric, folds[task]):
                    results.append({"task": task, "factor": "imbalance", "profile": profile, "option": opt, **row})
                    per_opt.append({"option": opt, **row})
            cols = [metric, f"{metric}_std"] + (["recall", "precision"] if task == "stage1" else ["macro_recall"])
            tbl = pd.DataFrame(per_opt).groupby("option", sort=False)[cols].mean()
            choice, best = pick_simplest(tbl, IMBALANCE_OPTIONS, metric)
            decisions.append({"task": task, "factor": "imbalance", "profile": profile, "chosen": choice,
                              "best_mean": best, "rule": "simplest within 1 std",
                              "chosen_score": round(tbl.loc[choice, metric], 4),
                              "best_score": round(tbl.loc[best, metric], 4),
                              "noise_band(1 std)": round(tbl.loc[best, f"{metric}_std"], 4)})
            if verbose:
                print(f"  [imbalance {task:<7} {profile:<6}] " + "  ".join(
                    f"{o}={tbl.loc[o, metric]:.4f}" for o in IMBALANCE_OPTIONS) + f"  -> {choice}", flush=True)

    dec = pd.DataFrame(decisions)
    profiles = {}
    for task in ["stage1", "stage2", "flat"]:
        profiles[task] = {}
        for profile in ["scaled", "tree"]:
            imb = dec[(dec.task == task) & (dec.factor == "imbalance") & (dec.profile == profile)].chosen.iloc[0]
            profiles[task][profile] = final[profile].with_(imbalance=imb)

    # ---- 3. sanity check: does the combined configuration beat the starting point? ----------------
    for task in ["stage1", "stage2"]:
        X, y, metric = data[task]
        for profile in ["scaled", "tree"]:
            for label, cfg in [("start", START[profile]), ("final", profiles[task][profile])]:
                for row in _score_option(X, y, task, cfg, profile, metric, folds[task]):
                    results.append({"task": task, "factor": "combined_check", "profile": profile, "option": label, **row})
    res = pd.DataFrame(results)
    return res, dec, profiles


def leakage_demo(X_train, y_train4):
    """Show what goes wrong when SMOTE / preprocessing see the validation folds."""
    from imblearn.over_sampling import SMOTE
    from sklearn.model_selection import cross_validate
    from src.model_definitions import SPECS
    from src.preprocessing import make_full_pipeline, make_preprocessor
    s1 = (y_train4 > 0).astype(int)
    cfg = START["tree"].with_(imputer=config.FALLBACK_IMPUTER)   # SMOTE needs complete rows
    folds = make_folds(s1)
    est = SPECS["lightgbm"].build()
    rows = []
    correct = cross_validate(make_full_pipeline(cfg.with_(imbalance="smote"), est), X_train, s1, cv=folds,
                             scoring=["average_precision", "precision", "recall"])
    rows.append({"experiment": "Correct: preprocessing + SMOTE inside each training fold",
                 **{k: correct[f"test_{k}"].mean() for k in ["average_precision", "precision", "recall"]}})
    Xt = make_preprocessor(cfg).fit_transform(X_train, s1)            # LEAK: fitted on all training rows
    Xs, ys = SMOTE(random_state=config.SEED).fit_resample(Xt, s1)     # LEAK: synthetic rows before splitting
    leak = cross_validate(SPECS["lightgbm"].build(), Xs, ys, cv=5, scoring=["average_precision", "precision", "recall"])
    rows.append({"experiment": "LEAKY: SMOTE applied before the CV split",
                 **{k: leak[f"test_{k}"].mean() for k in ["average_precision", "precision", "recall"]}})
    return pd.DataFrame(rows).rename(columns={"average_precision": "pr_auc"})


# ============================================================================= figures
def figures(res: pd.DataFrame):
    import matplotlib.pyplot as plt
    out = []
    groups = list(dict.fromkeys(f[0] for f in FACTORS))
    for factor in groups:
        d = res[(res.factor == factor) & (res.task == "stage1")]
        profiles = list(dict.fromkeys(d.profile))
        fig, axes = plt.subplots(1, len(profiles), figsize=(6.2 * len(profiles), 0.42 * d.option.nunique() + 1.8),
                                 squeeze=False)
        for ax, prof in zip(axes[0], profiles):
            dd = d[d.profile == prof]
            opts = list(dict.fromkeys(dd.option))
            models = list(dict.fromkeys(dd.model))
            h = 0.8 / len(models)
            for j, m in enumerate(models):
                v = dd[dd.model == m].set_index("option").reindex(opts)
                ax.barh(np.arange(len(opts)) + (j - (len(models) - 1) / 2) * h, v["pr_auc"], height=h * 0.9,
                        xerr=v["pr_auc_std"], color=[P.BLUE, P.ORANGE][j], label=P.pretty(m),
                        error_kw=dict(ecolor=P.INK2, lw=0.8, capsize=2))
            ax.set_yticks(range(len(opts)), opts)
            lo = dd["pr_auc"].min() - 0.05
            ax.set_xlim(max(0, lo), min(1.0, dd["pr_auc"].max() + 0.03))
            ax.set_title(f"{factor.replace('_', ' ')} - {prof} profile")
            ax.set_xlabel("Stage-1 PR-AUC (CV mean ± std)")
            ax.legend(fontsize=8, loc="upper center", bbox_to_anchor=(0.5, -0.16 - 0.4 / len(opts)), ncol=2)
            ax.grid(axis="y", visible=False)
            ax.invert_yaxis()
        fig.tight_layout()
        out.append(P.save(fig, "preprocessing", f"exp_{factor}"))
    # imbalance: one panel per task
    d = res[res.factor == "imbalance"]
    fig, axes = plt.subplots(1, 3, figsize=(16, 3.4))
    for ax, task in zip(axes, ["stage1", "stage2", "flat"]):
        metric = {"stage1": "pr_auc", "stage2": "macro_f1", "flat": "macro_f1"}[task]
        dd = d[d.task == task]
        piv = dd.pivot_table(index="option", columns="model", values=metric).reindex(IMBALANCE_OPTIONS)
        piv.plot.barh(ax=ax, color=[P.BLUE, P.ORANGE, P.AQUA, P.YELLOW][:piv.shape[1]], width=0.8)
        ax.set_title(f"class imbalance - {task} ({metric})")
        ax.set_xlim(max(0, piv.min().min() - 0.08), 1.0)
        ax.legend([P.pretty(c) for c in piv.columns], fontsize=7, loc="upper center", bbox_to_anchor=(0.5, -0.2), ncol=2)
        ax.set_ylabel("")
        ax.grid(axis="y", visible=False)
        ax.invert_yaxis()
    fig.tight_layout()
    out.append(P.save(fig, "preprocessing", "exp_imbalance"))
    return out


def save(res, dec, profiles, leak=None):
    res.to_csv(config.RESULTS_DIR / "preprocessing_results.csv", index=False)
    dec.to_csv(config.RESULTS_DIR / "preprocessing_decisions.csv", index=False)
    if leak is not None:
        leak.to_csv(config.RESULTS_DIR / "leakage_demo.csv", index=False)
    with open(config.RESULTS_DIR / "final_preprocessing_config.json", "w") as f:
        json.dump({t: {p: c.as_dict() for p, c in d.items()} for t, d in profiles.items()}, f, indent=2)


def load_profiles():
    with open(config.RESULTS_DIR / "final_preprocessing_config.json") as f:
        raw = json.load(f)
    return {t: {p: PrepConfig(**c) for p, c in d.items()} for t, d in raw.items()}
