"""
train.py - run the whole experiment, phase by phase.

    python train.py                 # everything (about 1 hour on a 2-core laptop)
    python train.py --step data     # one phase: data | prep | stage1 | stage2 | flat | final | explain | fairness
    FAST=1 python train.py          # quick smoke test (3 folds, 2 trials) - same code path

Each phase saves its outputs (results/, models/, figures/), and later phases read them, so a
phase can be re-run on its own. The held-out test set is created in the 'data' phase and is
only used in the 'stage1/stage2/flat' phases to REPORT the test score of models that were
already selected and tuned on the training set, and in 'final', 'explain' and 'fairness'.
"""
import argparse
import json
import time
import warnings

import joblib
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

import config
from src import data_cleaning as dc
from src import portable_xgb  # noqa: F401  (saved XGBoost models load on any OS)
from src import eda
from src import model_evaluation as ev
from src import plotting as P
from src import preprocessing_experiments as pe
from src.data_loader import features_and_target, load_clean, load_raw
from src.hyperparameter_tuning import best_params, history_frame, tune
from src.model_definitions import SPECS, scores_for
from src.model_training import evaluate_all, fit_final, make_folds, prep_for

warnings.filterwarnings("ignore", category=UserWarning)
warnings.filterwarnings("ignore", category=FutureWarning)
R, F, M = config.RESULTS_DIR, config.FIGURES_DIR, config.MODELS_DIR
OOF_DIR = R / "oof"
TASK_DIR = {"stage1": "stage1", "stage2": "stage2", "flat": "flat_classifier"}
PRIMARY = {"stage1": config.STAGE1_PRIMARY, "stage2": config.STAGE2_PRIMARY, "flat": config.FLAT_PRIMARY}


def banner(msg):
    print(f"\n{'=' * 90}\n{msg}\n{'=' * 90}", flush=True)


# ============================================================================= shared data access
def get_split():
    """Return X_train, X_test, y_train, y_test (4-class ids) using the saved split."""
    clean = load_clean()
    split = pd.read_csv(config.SPLIT_FILE, dtype={"patient_id": str})
    clean = clean.merge(split, on="patient_id", validate="one_to_one")
    X, y = features_and_target(clean)
    tr, te = (clean.split == "train").values, (clean.split == "test").values
    return X[tr].reset_index(drop=True), X[te].reset_index(drop=True), y[tr].reset_index(drop=True), \
        y[te].reset_index(drop=True), clean[tr].reset_index(drop=True), clean[te].reset_index(drop=True)


def task_data(task, X, y):
    """Targets for each task. Stage 2 uses ONLY abnormal patients (labels 0..2)."""
    if task == "stage1":
        return X, (y > 0).astype(int)
    if task == "stage2":
        m = y > 0
        return X[m].reset_index(drop=True), (y[m] - 1).reset_index(drop=True)
    return X, y


# ============================================================================= phase 1: data
def step_data():
    banner("PHASE 2 - dataset understanding and cleaning")
    raw = load_raw()
    clean, log = dc.clean_dataset(raw)
    dc.save_clean(clean, log, raw)
    print(log.to_frame()[["step", "rows_before", "rows_after"]].to_string(index=False))
    # stratified split on the 4 classes -> the rare Hyperthyroid class has the same share in both parts
    idx_tr, idx_te = train_test_split(np.arange(len(clean)), test_size=config.TEST_SIZE,
                                      stratify=clean["target_class"], random_state=config.SEED)
    split = pd.DataFrame({"patient_id": clean.patient_id, "split": "train"})
    split.loc[idx_te, "split"] = "test"
    split.to_csv(config.SPLIT_FILE, index=False)
    tbl = pd.crosstab(clean.target_class, split.split).reindex(config.CLASS_NAMES)
    tbl["train %"] = (tbl.train / tbl.train.sum() * 100).round(1)
    tbl["test %"] = (tbl.test / tbl.test.sum() * 100).round(1)
    tbl.to_csv(R / "split_summary.csv")
    print(tbl)
    train = clean.iloc[idx_tr]
    eda.class_distribution_figure(clean, raw["target"].map(dc.diagnosis_to_class))
    eda.missing_figure(train).to_csv(R / "missingness_chi2.csv", index=False)
    eda.labs_by_class_figure(train)
    eda.correlation_figure(train)
    eda.skew_table(train).to_csv(R / "skewness.csv")
    eda.outlier_table(train).to_csv(R / "iqr_outliers.csv", index=False)
    eda.dataset_overview(raw, clean).to_csv(R / "dataset_overview.csv", index=False)


# ============================================================================= phase 2: preprocessing
def step_prep():
    banner("PHASE 5 - preprocessing experiments (cross-validated, training set only)")
    X_tr, _, y_tr, *_ = get_split()
    t = time.time()
    res, dec, profiles = pe.run(X_tr, y_tr)
    leak = pe.leakage_demo(X_tr, y_tr)
    pe.save(res, dec, profiles, leak)
    pe.figures(res)
    print(dec.to_string(index=False))
    print(leak.round(4).to_string(index=False))
    print(f"preprocessing experiments took {time.time() - t:.0f}s")


# ============================================================================= phases 3/4/7: models
def step_task(task):
    banner(f"PHASES 3-4, 6-7 - ten algorithms for {task}")
    X_tr, X_te, y_tr, y_te, *_ = get_split()
    X, y = task_data(task, X_tr, y_tr)
    Xt, yt = task_data(task, X_te, y_te)
    profiles = pe.load_profiles()[task]
    primary = PRIMARY[task]
    folds = make_folds(y)                               # tuning folds (seed 42)
    fresh = make_folds(y, seed=config.SEED + 1)         # fresh folds for the final, less optimistic comparison

    print("  baseline (default hyper-parameters):")
    base_summary, _ = evaluate_all(X, y, task, profiles, folds=folds)
    base_summary.to_csv(R / f"{task}_baseline_cv.csv")

    # ---- Optuna: every algorithm explored (stage1/stage2); the top-k get extra trials
    top = list(base_summary.index[:config.TOP_K_TUNE])
    to_explore = config.ALGORITHMS if task != "flat" else top
    histories, chosen, tune_rows = [], {}, []
    for key in to_explore:
        n = config.EXPLORE_TRIALS + (config.EXTRA_TRIALS if key in top else 0)
        study, secs = tune(key, X, y, task, prep_for(key, profiles), folds, n)
        histories.append(history_frame(study, task, key))
        tuned_score, base_score = study.best_value, base_summary.loc[key, primary]
        use_tuned = tuned_score > base_score
        chosen[key] = best_params(study) if use_tuned else {}
        tune_rows.append({"model": key, "trials": n, "seconds": round(secs, 1), "baseline_cv": base_score,
                          "best_trial_cv": tuned_score, "kept": "tuned" if use_tuned else "baseline (tuning did not help)",
                          "params": json.dumps(chosen[key], default=str)})
        print(f"  tuned {key:<20} {n:>2} trials  baseline {base_score:.4f} -> best trial {tuned_score:.4f}  "
              f"({secs:.0f}s)", flush=True)
    pd.DataFrame(tune_rows).to_csv(R / f"{task}_tuning_summary.csv", index=False)
    pd.concat(histories).to_csv(R / f"{task}_optuna_history.csv", index=False)

    # ---- fair final comparison on FRESH folds (tuned where tuning ran, defaults otherwise)
    print("  re-scoring all 10 on a fresh fold split:")
    summary, full = evaluate_all(X, y, task, profiles, params_by_model=chosen, folds=fresh, folds_key="fresh")
    summary["tuning"] = ["optuna" if chosen.get(k) else "default" for k in summary.index]
    OOF_DIR.mkdir(exist_ok=True, parents=True)
    fold_rows = []
    for k, r in full.items():
        np.savez(OOF_DIR / f"{task}_{k}.npz", pred=r["oof_pred"], score=r["oof_score"], y=y.values,
                 proba=r["scores_are_probabilities"])
        fold_rows.append(r["folds"].assign(model=k))
    pd.concat(fold_rows).to_csv(R / f"{task}_cv_folds.csv", index=False)
    best = summary[primary].idxmax()

    # ---- fit all ten on the full training set; REPORT (not select on) their held-out test scores
    out_dir = M / TASK_DIR[task]
    out_dir.mkdir(parents=True, exist_ok=True)
    test_rows, test_preds = [], {}
    for k in config.ALGORITHMS:
        cfg = prep_for(k, profiles)
        pipe, fit_s = fit_final(k, X, y, cfg, chosen.get(k), need_proba=(task == "stage2" and k == best))
        t0 = time.time()
        pred = np.asarray(pipe.predict(Xt)).astype(int)
        score, _ = scores_for(pipe, Xt)
        pred_ms = (time.time() - t0) / len(Xt) * 1e6
        m = ev.metrics_for(task, yt, pred, score)
        test_rows.append({"model": k, **{f"test_{a}": b for a, b in m.items()}, "full_fit_seconds": fit_s,
                          "test_predict_ms_per_1k": pred_ms})
        test_preds[k] = (yt.values, pred, score)
        joblib.dump({"pipeline": pipe, "key": k, "task": task, "params": chosen.get(k, {}),
                     "prep": cfg.as_dict()}, out_dir / f"{k}.joblib", compress=3)
    test_df = pd.DataFrame(test_rows).set_index("model")
    table = summary.join(test_df)
    table.insert(0, "algorithm", [SPECS[k].name for k in table.index])
    table["selected"] = table.index == best
    table.to_csv(R / f"{task}_results.csv")
    joblib.dump(test_preds, OOF_DIR / f"{task}_test_predictions.joblib")

    # ---- figures
    model_figures(task, summary, full, y, best, base_summary, pd.concat(histories))
    with open(R / f"{task}_selection.json", "w") as f:
        json.dump({"best": best, "primary": primary, "cv_mean": summary.loc[best, primary],
                   "cv_std": summary.loc[best, f"{primary}_std"], "params": chosen.get(best, {}),
                   "prep": prep_for(best, profiles).as_dict(),
                   "within_one_std_of_best": [k for k in summary.index if summary.loc[k, primary] >=
                                              summary.loc[best, primary] - summary.loc[best, f"{primary}_std"]]},
                  f, indent=2, default=str)
    cols = [primary, f"{primary}_std", f"test_{primary}", "fit_seconds", "tuning"]
    print(table[cols].round(4).to_string())
    print(f"  BEST {task}: {best}")
    update_best_parameters(task, chosen, best)


def update_best_parameters(task, chosen, best):
    path = R / "best_parameters.json"
    data = json.load(open(path)) if path.exists() else {}
    data[task] = {"selected_algorithm": best, "parameters": {k: chosen.get(k, "defaults") for k in config.ALGORITHMS}}
    json.dump(data, open(path, "w"), indent=2, default=str)


def model_figures(task, summary, full, y, best, base_summary, hist):
    import matplotlib.pyplot as plt
    primary = PRIMARY[task]
    ev.plot_model_bars(summary, primary, f"{task}: 10 algorithms, CV {primary} (fresh folds, mean ± std)",
                       "model_comparison", f"{task}_{primary}_bars", std_col=f"{primary}_std", best=best)
    second = "roc_auc" if task == "stage1" else "balanced_accuracy"
    ev.plot_model_bars(summary, second, f"{task}: 10 algorithms, CV {second}", "model_comparison",
                       f"{task}_{second}_bars", best=best)
    fold_df = pd.concat([r["folds"].assign(model=k) for k, r in full.items()])
    ev.plot_cv_folds(fold_df, primary, "model_comparison", f"{task}_cv_folds", f"{task}: per-fold {primary}")
    ev.plot_confusion_grid({k: (y.values, r["oof_pred"]) for k, r in full.items()}, task, "confusion_matrices",
                           f"{task}_oof_all_models", f"{task}: out-of-fold confusion matrices")
    if task == "stage1":
        ev.plot_roc_pr({k: (y.values, r["oof_score"] if r["oof_score"].ndim == 1 else r["oof_score"][:, 1])
                        for k, r in full.items()}, "model_comparison", "stage1_roc_pr_oof",
                       "Stage 1: out-of-fold ROC and PR curves (10 algorithms)", highlight=best)
    # baseline vs tuned
    comp = pd.DataFrame({"baseline": base_summary[primary], "tuned (fresh folds)": summary[primary]}).sort_values(
        "tuned (fresh folds)")
    fig, ax = plt.subplots(figsize=(7.5, 0.42 * len(comp) + 1.2))
    yy = np.arange(len(comp))
    ax.barh(yy - 0.2, comp["baseline"], height=0.38, color=P.LIGHT_BLUE, label="baseline (defaults)")
    ax.barh(yy + 0.2, comp["tuned (fresh folds)"], height=0.38, color=P.BLUE, label="after Optuna")
    ax.set_yticks(yy, [P.pretty(k) for k in comp.index])
    ax.set_xlim(max(0, comp.min().min() - 0.08), 1.0)
    ax.set_xlabel(f"CV {primary}")
    ax.set_title(f"{task}: baseline vs tuned")
    ax.legend(loc="lower right", fontsize=8)
    ax.grid(axis="y", visible=False)
    P.save(fig, "model_comparison", f"{task}_baseline_vs_tuned")
    # optuna history for the tuned models
    fig, ax = plt.subplots(figsize=(8, 3.4))
    for i, (k, h) in enumerate(hist.groupby("model")):
        ax.plot(h["trial"], h["best_so_far"], lw=1.6, label=P.pretty(k))
    ax.set_xlabel("Optuna trial")
    ax.set_ylabel(f"best CV {primary} so far")
    ax.set_title(f"{task}: Optuna optimisation history")
    ax.legend(fontsize=7, ncol=2, loc="lower right")
    P.save(fig, "model_comparison", f"{task}_optuna_history")


# ============================================================================= phase 9 + final system
def step_final():
    banner("PHASES 4, 9 - final two-stage system, calibration, threshold, test evaluation")
    from sklearn.metrics import f1_score
    from src.calibration import Calibrator, choose_threshold, compare_calibrators, reliability_figure
    from src.prediction_pipeline import TwoStageModel
    X_tr, X_te, y_tr, y_te, _, clean_te = get_split()
    sel = {t: json.load(open(R / f"{t}_selection.json")) for t in ["stage1", "stage2", "flat"]}
    s1_key, s2_key, flat_key = sel["stage1"]["best"], sel["stage2"]["best"], sel["flat"]["best"]

    # ---- calibration + threshold from OUT-OF-FOLD training predictions of the selected Stage-1 model
    oof = np.load(OOF_DIR / f"stage1_{s1_key}.npz")
    score = oof["score"][:, 1] if oof["score"].ndim == 2 else oof["score"]
    ytr1 = oof["y"]
    cal_tbl, cross = compare_calibrators(score, ytr1, bool(oof["proba"]))
    # Calibration exists to make predicted risks match observed rates, so the method is chosen by the
    # (cross-fitted) expected calibration error; Brier score and log-loss are reported alongside.
    method = cal_tbl["ece"].idxmin()
    calibrator = Calibrator(method).fit(score, ytr1)
    thr = choose_threshold(ytr1, calibrator.predict(score))
    default_thr = 0.5
    cal_tbl["selected"] = cal_tbl.index == method
    cal_tbl.to_csv(R / "calibration_comparison.csv")
    reliability_figure(ytr1, cross, thr, calibrator.predict(score))
    print(cal_tbl.round(4))
    print("threshold:", thr)

    stage1 = joblib.load(M / "stage1" / f"{s1_key}.joblib")["pipeline"]
    stage2 = joblib.load(M / "stage2" / f"{s2_key}.joblib")["pipeline"]
    flat = joblib.load(M / "flat_classifier" / f"{flat_key}.joblib")["pipeline"]
    model = TwoStageModel(stage1, calibrator, thr["threshold"], stage2, s1_key, s2_key)

    # ---- test-set evaluation (first and only use of the test set for the final system)
    yt1 = (y_te > 0).astype(int).values
    risk = model.risk(X_te)
    raw = model.raw_score(X_te)
    s1_rows = []
    for name, pred in [(f"threshold {thr['threshold']:.3f} (selected on OOF)", risk >= thr["threshold"]),
                       ("default threshold 0.5 on calibrated risk", risk >= default_thr)]:
        m = ev.binary_metrics(yt1, pred.astype(int), risk)
        from sklearn.metrics import brier_score_loss
        m["brier"] = brier_score_loss(yt1, np.clip(risk, 0, 1))
        m["ece"] = ev.expected_calibration_error(yt1, risk)
        s1_rows.append({"stage1_rule": name, **m})
    s1_test = pd.DataFrame(s1_rows).set_index("stage1_rule")
    s1_test.to_csv(R / "stage1_test_threshold.csv")

    # stage 2 on TRUE abnormal test patients (independent of stage 1)
    abn = (y_te > 0).values
    p2 = np.asarray(stage2.predict(X_te[abn])).astype(int)
    s2_scores = np.asarray(stage2.predict_proba(X_te[abn]))
    s2_alone = ev.multiclass_metrics(y_te[abn].values - 1, p2, s2_scores, n_classes=3)

    # end-to-end two-stage, flat, baselines
    p_two = model.predict(X_te)
    p_flat = np.asarray(flat.predict(X_te)).astype(int)
    flat_scores, _ = scores_for(flat, X_te)
    tsh = X_te["TSH"]
    p_rule = np.select([tsh > config.TSH_HIGH, tsh < config.TSH_LOW], [1, 2], 0)
    two_scores = np.column_stack([1 - risk, risk[:, None] * model.type_probabilities(X_te)])
    systems = {"Dummy (always Normal)": (np.zeros(len(y_te), dtype=int), None),
               "Clinical rule (TSH outside 0.4-4.0)": (p_rule, None),
               f"Flat 4-class ({SPECS[flat_key].name})": (p_flat, flat_scores),
               f"Two-stage ({SPECS[s1_key].name} -> {SPECS[s2_key].name})": (p_two, two_scores)}
    rows, mf1 = [], lambda a, b: f1_score(a, b, average="macro", labels=range(4), zero_division=0)
    for name, (p, sc) in systems.items():
        m = ev.multiclass_metrics(y_te.values, p, sc, n_classes=4)
        lo, hi = ev.bootstrap_ci(y_te.values, p, mf1)
        rows.append({"system": name, **m, "macro_f1_ci95": f"[{lo:.3f}, {hi:.3f}]",
                     "screening_recall": ev.binary_metrics(yt1, (p > 0).astype(int))["recall"],
                     "screening_precision": ev.binary_metrics(yt1, (p > 0).astype(int))["precision"],
                     "missed_abnormal": int(((p == 0) & (yt1 == 1)).sum()),
                     "false_alarms": int(((p > 0) & (yt1 == 0)).sum())})
    final = pd.DataFrame(rows).set_index("system")
    final.to_csv(R / "final_comparison.csv")
    two_name, flat_name = list(systems)[3], list(systems)[2]
    a, b, pv = ev.mcnemar(y_te.values, p_two, p_flat)
    a2, b2, pv2 = ev.mcnemar(y_te.values, p_two, p_rule)
    mc = pd.DataFrame([{"comparison": "two-stage vs flat", "only_two_stage_right": a, "only_other_right": b, "p_value": pv},
                       {"comparison": "two-stage vs clinical rule", "only_two_stage_right": a2, "only_other_right": b2,
                        "p_value": pv2}])
    mc.to_csv(R / "mcnemar_tests.csv", index=False)
    with open(R / "classification_reports.txt", "w") as f:
        f.write(f"STAGE 1 alone ({s1_key}, threshold {thr['threshold']:.3f}) - test set\n")
        f.write(ev.report_text(yt1, (risk >= thr["threshold"]).astype(int), "stage1") + "\n")
        f.write(f"STAGE 2 alone ({s2_key}) - TRUE abnormal test patients\n")
        f.write(ev.report_text(y_te[abn].values - 1, p2, "stage2") + "\n")
        f.write("TWO-STAGE end-to-end - test set\n" + ev.report_text(y_te.values, p_two, "flat") + "\n")
        f.write(f"FLAT 4-class ({flat_key}) - test set\n" + ev.report_text(y_te.values, p_flat, "flat") + "\n")
    pd.DataFrame([{"evaluation": "Stage 2 alone on true abnormal test patients", "model": s2_key, **s2_alone}]).to_csv(
        R / "stage2_test_independent.csv", index=False)

    # figures
    ev.plot_single_confusion(y_te.values, p_two, "flat", "confusion_matrices", "test_two_stage", f"Two-stage system (test)")
    ev.plot_single_confusion(y_te.values, p_flat, "flat", "confusion_matrices", "test_flat", f"Flat {SPECS[flat_key].name} (test)")
    ev.plot_single_confusion(y_te[abn].values - 1, p2, "stage2", "confusion_matrices", "test_stage2_alone",
                             "Stage 2 on true abnormal patients (test)")
    ev.plot_single_confusion(yt1, (risk >= thr["threshold"]).astype(int), "stage1", "confusion_matrices",
                             "test_stage1", "Stage 1 at selected threshold (test)")
    final_bars(final)
    final_roc(yt1, risk, y_te[abn].values - 1, s2_scores)
    curves(s1_key, s2_key, X_tr, y_tr)

    # ---- save the final system
    meta = {"stage1_model": s1_key, "stage2_model": s2_key, "flat_model": flat_key, "calibration": method,
            "threshold": thr, "precision_target": config.PRECISION_TARGET,
            "stage1_prep": sel["stage1"]["prep"], "stage2_prep": sel["stage2"]["prep"],
            "stage1_params": sel["stage1"]["params"], "stage2_params": sel["stage2"]["params"],
            "test_results": final.drop(columns=["macro_f1_ci95"]).round(4).to_dict(orient="index"),
            "train_medians": X_tr[config.NUMERIC_COLS].median().round(3).to_dict(),
            "n_train": len(X_tr), "n_test": len(X_te), "seed": config.SEED}
    config.FINAL_MODEL_FILE.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump({"model": model, "flat": flat, "meta": meta}, config.FINAL_MODEL_FILE, compress=3)
    json.dump(meta, open(R / "final_model_meta.json", "w"), indent=2, default=str)
    # test predictions used later by explain / fairness / evaluate.py consistency check
    pd.DataFrame({"patient_id": clean_te.patient_id, "true": y_te, "two_stage": p_two, "flat": p_flat,
                  "risk": risk, "raw_score": raw}).to_csv(R / "test_predictions.csv", index=False)

    # ---- evidence for the app's required inputs (reported only; no model choice depends on it)
    from sklearn.metrics import precision_score, recall_score
    req = {}
    for name, mask in [("TSH present", X_te["TSH"].notna()), ("TSH missing", X_te["TSH"].isna())]:
        m = mask.values
        t, p = y_te.values[m] > 0, p_two[m] > 0
        req[name] = {"patients": int(m.sum()), "abnormal": int(t.sum()),
                     "screening_recall": round(float(recall_score(t, p, zero_division=0)), 3),
                     "screening_precision": round(float(precision_score(t, p, zero_division=0)), 3)}
    req["age_missing_share_train"] = round(float(X_tr["age"].isna().mean()), 4)
    json.dump(req, open(R / "required_inputs.json", "w"), indent=2)
    print(s1_test.round(4).to_string())
    print(final.round(4).to_string())
    print(mc.to_string(index=False))


def final_bars(final):
    import matplotlib.pyplot as plt
    metrics = ["macro_f1", "balanced_accuracy", "mcc", "screening_recall", "screening_precision"]
    d = final[metrics]
    fig, ax = plt.subplots(figsize=(10, 3.8))
    w = 0.8 / len(d)
    colors = [P.MUTED, P.YELLOW, P.AQUA, P.BLUE]
    for i, (name, row) in enumerate(d.iterrows()):
        ax.bar(np.arange(len(metrics)) + (i - (len(d) - 1) / 2) * w, row.values, width=w * 0.92,
               color=colors[i % 4], label=name)
    ax.set_xticks(range(len(metrics)), [m.replace("_", " ") for m in metrics])
    ax.set_ylim(0, 1.05)
    ax.set_title("Held-out test set: final systems vs baselines")
    ax.legend(fontsize=8, loc="upper left", bbox_to_anchor=(1, 1))
    ax.grid(axis="x", visible=False)
    P.save(fig, "model_comparison", "final_test_comparison")


def final_roc(yt1, risk, y2, s2):
    import matplotlib.pyplot as plt
    from sklearn.metrics import auc, precision_recall_curve, roc_curve
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.2))
    fpr, tpr, _ = roc_curve(yt1, risk)
    axes[0].plot(fpr, tpr, color=P.ORANGE, label=f"Stage 1 abnormal (AUC {auc(fpr, tpr):.3f})")
    for j, c in enumerate(config.STAGE2_NAMES):
        f2, t2, _ = roc_curve(y2 == j, s2[:, j])
        axes[0].plot(f2, t2, color=P.CLASS_COLORS[c], lw=1.4, label=f"Stage 2 {c} vs rest (AUC {auc(f2, t2):.3f})")
    axes[0].plot([0, 1], [0, 1], "--", color=P.MUTED, lw=1)
    axes[0].set_xlabel("false-positive rate")
    axes[0].set_ylabel("true-positive rate")
    axes[0].set_title("ROC curves (test set)")
    axes[0].legend(fontsize=8, loc="lower right")
    pr, rc, _ = precision_recall_curve(yt1, risk)
    axes[1].plot(rc, pr, color=P.ORANGE, label="Stage 1 abnormal")
    for j, c in enumerate(config.STAGE2_NAMES):
        p2, r2, _ = precision_recall_curve(y2 == j, s2[:, j])
        axes[1].plot(r2, p2, color=P.CLASS_COLORS[c], lw=1.4, label=f"Stage 2 {c}")
    axes[1].set_xlabel("recall")
    axes[1].set_ylabel("precision")
    axes[1].set_title("Precision-recall curves (test set)")
    axes[1].legend(fontsize=8, loc="lower left")
    fig.tight_layout()
    P.save(fig, "model_comparison", "final_roc_pr_test")


def curves(s1_key, s2_key, X_tr, y_tr):
    """Learning curves (bias/variance) for the two selected models, on the training set only."""
    import matplotlib.pyplot as plt
    from sklearn.base import clone
    from sklearn.model_selection import learning_curve
    fig, axes = plt.subplots(1, 2, figsize=(12, 3.8))
    for ax, task, key, scoring in [(axes[0], "stage1", s1_key, "average_precision"),
                                   (axes[1], "stage2", s2_key, "f1_macro")]:
        X, y = task_data(task, X_tr, y_tr)
        pipe = clone(joblib.load(M / TASK_DIR[task] / f"{key}.joblib")["pipeline"])
        sizes, tr, va = learning_curve(pipe, X, y, cv=make_folds(y), scoring=scoring,
                                       train_sizes=np.linspace(0.15, 1.0, 5), n_jobs=1)
        for sc, col, lab in [(tr, P.ORANGE, "training score"), (va, P.BLUE, "validation score")]:
            ax.plot(sizes, sc.mean(1), "o-", color=col, ms=5, label=lab)
            ax.fill_between(sizes, sc.mean(1) - sc.std(1), sc.mean(1) + sc.std(1), color=col, alpha=0.12, lw=0)
        ax.set_xlabel("training patients")
        ax.set_ylabel(scoring)
        ax.set_title(f"Learning curve - {task} {P.pretty(key)}")
        ax.legend(loc="lower right")
        pd.DataFrame({"train_size": sizes, "train_mean": tr.mean(1), "val_mean": va.mean(1),
                      "val_std": va.std(1)}).to_csv(R / f"learning_curve_{task}.csv", index=False)
    fig.tight_layout()
    P.save(fig, "model_comparison", "learning_curves")


# ============================================================================= phase 10: SHAP
def step_explain():
    banner("PHASE 10 - SHAP explainability")
    import matplotlib.pyplot as plt
    import shap
    from sklearn.inspection import permutation_importance
    from src.explainability import PipelineExplainer, global_importance
    X_tr, X_te, y_tr, y_te, *_ = get_split()
    bundle = joblib.load(config.FINAL_MODEL_FILE)
    model = bundle["model"]
    rng = np.random.RandomState(config.SEED)
    sample = X_te.iloc[rng.choice(len(X_te), size=min(len(X_te), 400 if not config.FAST else 60), replace=False)]

    e1 = PipelineExplainer(model.stage1, model.stage1_key, X_tr, output=1)
    sv1 = e1(sample)
    plt.figure()
    shap.plots.beeswarm(sv1, max_display=14, show=False)
    plt.title(f"Stage 1 ({P.pretty(model.stage1_key)}): what pushes towards 'Abnormal'")
    P.save(plt.gcf(), "explainability", "shap_stage1_summary")
    imp1 = global_importance(sv1)
    imp1.to_csv(R / "shap_stage1_importance.csv", header=["mean_abs_shap"])
    fig, ax = plt.subplots(figsize=(7, 4.6))
    top = imp1.head(15)[::-1]
    ax.barh(top.index, top.values, color=P.BLUE, height=0.62)
    ax.set_xlabel(f"mean |SHAP| ({e1.scale})")
    ax.set_title("Stage 1 global feature importance (SHAP)")
    ax.grid(axis="y", visible=False)
    P.save(fig, "explainability", "shap_stage1_bar")

    # one waterfall per true class (a correctly screened patient each)
    pred = model.predict(X_te)
    for c, name in enumerate(config.CLASS_NAMES):
        idx = np.where((y_te.values == c) & (pred == c))[0]
        if len(idx) == 0:
            continue
        ex = e1(X_te.iloc[[idx[0]]])
        plt.figure()
        shap.plots.waterfall(ex[0], max_display=10, show=False)
        plt.title(f"Stage 1 explanation - a {name} test patient (risk {model.risk(X_te.iloc[[idx[0]]])[0]:.0%})")
        P.save(plt.gcf(), "explainability", f"shap_waterfall_{name.lower()}")

    # stage 2: per-class importance
    abn = X_te[y_te.values > 0]
    imps = {}
    for j, cname in enumerate(config.STAGE2_NAMES):
        e2 = PipelineExplainer(model.stage2, model.stage2_key, X_tr[y_tr.values > 0], output=j)
        imps[cname] = global_importance(e2(abn.iloc[: (300 if not config.FAST else 40)]))
    imp2 = pd.DataFrame(imps)
    imp2.to_csv(R / "shap_stage2_importance.csv")
    top2 = imp2.loc[imp2.sum(axis=1).sort_values(ascending=False).index[:12]][::-1]
    fig, ax = plt.subplots(figsize=(8, 4.6))
    yy, w = np.arange(len(top2)), 0.27
    for j, cname in enumerate(config.STAGE2_NAMES):
        ax.barh(yy + (j - 1) * w, top2[cname], height=w * 0.92, color=P.CLASS_COLORS[cname], label=cname)
    ax.set_yticks(yy, top2.index)
    ax.set_xlabel("mean |SHAP| for that class")
    ax.set_title(f"Stage 2 ({P.pretty(model.stage2_key)}): most important features per type")
    ax.legend(fontsize=8)
    ax.grid(axis="y", visible=False)
    P.save(fig, "explainability", "shap_stage2_per_class")

    # model-agnostic check on ORIGINAL input columns: permutation importance on the test set
    rows = []
    for task, pipe, X, y, scoring in [("stage1", model.stage1, X_te, (y_te > 0).astype(int), "average_precision"),
                                      ("stage2", model.stage2, X_te[y_te.values > 0], y_te[y_te.values > 0] - 1, "f1_macro")]:
        r = permutation_importance(pipe, X, y, scoring=scoring, n_repeats=5 if not config.FAST else 2,
                                   random_state=config.SEED)
        rows.append(pd.DataFrame({"task": task, "feature": X.columns, "importance_mean": r.importances_mean,
                                  "importance_std": r.importances_std}))
    perm = pd.concat(rows)
    perm.to_csv(R / "permutation_importance.csv", index=False)
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.6))
    for ax, task in zip(axes, ["stage1", "stage2"]):
        d = perm[perm.task == task].sort_values("importance_mean").tail(12)
        ax.barh(d.feature, d.importance_mean, xerr=d.importance_std, color=P.BLUE, height=0.6,
                error_kw=dict(ecolor=P.INK2, lw=1, capsize=2))
        ax.set_title(f"{task}: permutation importance (drop in score when shuffled)")
        ax.grid(axis="y", visible=False)
    fig.tight_layout()
    P.save(fig, "explainability", "permutation_importance")
    print(imp1.head(10).round(4))
    print(imp2.head(10).round(4))


# ============================================================================= phase 11: fairness
def step_fairness():
    banner("PHASE 11 - fairness analysis")
    from src.fairness_analysis import fairness_figure, fairness_table
    _, X_te, _, y_te, *_ = get_split()
    pred = pd.read_csv(R / "test_predictions.csv")
    tbl = fairness_table(X_te, (y_te > 0).astype(int).values, (pred.two_stage > 0).astype(int).values)
    tbl.to_csv(R / "fairness_results.csv", index=False)
    fairness_figure(tbl)
    print(tbl[["attribute", "group", "patients", "abnormal", "precision", "recall", "false_positive_rate",
               "false_negative_rate", "selection_rate"]].round(3).to_string(index=False))


def step_figures():
    """Redraw the summary bar charts and preprocessing figures from saved results (no retraining)."""
    pe.figures(pd.read_csv(R / "preprocessing_results.csv"))
    for task, primary in PRIMARY.items():
        df = pd.read_csv(R / f"{task}_results.csv", index_col=0)
        best = json.load(open(R / f"{task}_selection.json"))["best"]
        ev.plot_model_bars(df, primary, f"{task}: 10 algorithms, CV {primary} (fresh folds, mean ± std)",
                           "model_comparison", f"{task}_{primary}_bars", std_col=f"{primary}_std", best=best)
        second = "roc_auc" if task == "stage1" else "balanced_accuracy"
        ev.plot_model_bars(df, second, f"{task}: 10 algorithms, CV {second}", "model_comparison",
                           f"{task}_{second}_bars", best=best)


STEPS = {"data": step_data, "prep": step_prep, "stage1": lambda: step_task("stage1"),
         "stage2": lambda: step_task("stage2"), "flat": lambda: step_task("flat"), "final": step_final,
         "explain": step_explain, "fairness": step_fairness, "figures": step_figures}

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--step", default="all", choices=["all"] + list(STEPS))
    args = ap.parse_args()
    t0 = time.time()
    for name, fn in STEPS.items():
        if args.step in ("all", name):
            fn()
    print(f"\nDone in {(time.time() - t0) / 60:.1f} min.")
