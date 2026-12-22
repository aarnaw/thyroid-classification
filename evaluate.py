"""
evaluate.py - verification in a FRESH process (Phase 14). Run after train.py:   python evaluate.py

Checks, each printed as PASS / FAIL and written to results/verification_report.txt:
  1. every expected output file exists
  2. all 30 saved per-task pipelines (10 algorithms x Stage 1 / Stage 2 / flat) load and predict
  3. the saved two-stage model reproduces the test-set predictions made during training exactly
     -> training-time and prediction-time preprocessing are identical
  4. the saved test metrics are reproduced from those predictions
  5. predictions for hand-made valid inputs, including missing labs, no labs, an unseen referral
     source and an impossible age
  6. every one of the four target classes is predicted for some test patients
  7. the app's input path (form dict -> patient_frame) gives the same result as the dataset path
"""
import json
import sys
import traceback

import joblib
import numpy as np
import pandas as pd

import config
from src import model_evaluation as ev
from src.data_loader import features_and_target, load_clean
from src.prediction_pipeline import patient_frame

R = config.RESULTS_DIR
lines, failures = [], []


def check(name, fn):
    try:
        detail = fn()
        lines.append(f"PASS  {name}" + (f"  - {detail}" if detail else ""))
    except Exception as e:  # noqa: BLE001
        failures.append(name)
        lines.append(f"FAIL  {name}  - {e}")
        traceback.print_exc()
    print(lines[-1], flush=True)


def test_split():
    clean = load_clean()
    split = pd.read_csv(config.SPLIT_FILE, dtype={"patient_id": str})
    clean = clean.merge(split, on="patient_id")
    te = clean[clean.split == "test"].reset_index(drop=True)
    X, y = features_and_target(te)
    return X, y, te


bundle = joblib.load(config.FINAL_MODEL_FILE)
model, flat, meta = bundle["model"], bundle["flat"], bundle["meta"]
X_te, y_te, te = test_split()


def files_exist():
    need = ["stage1_results.csv", "stage2_results.csv", "flat_results.csv", "preprocessing_results.csv",
            "final_comparison.csv", "best_parameters.json", "cleaning_summary.csv", "data_dictionary.csv",
            "missing_value_report.csv", "calibration_comparison.csv", "fairness_results.csv",
            "shap_stage1_importance.csv", "final_preprocessing_config.json"]
    missing = [f for f in need if not (R / f).exists()]
    figs = list(config.FIGURES_DIR.rglob("*.png"))
    assert not missing, f"missing {missing}"
    return f"{len(need)} result files, {len(figs)} figures"


def all_saved_models():
    n = 0
    for task, folder in [("stage1", "stage1"), ("stage2", "stage2"), ("flat", "flat_classifier")]:
        for k in config.ALGORITHMS:
            b = joblib.load(config.MODELS_DIR / folder / f"{k}.joblib")
            p = b["pipeline"].predict(X_te.head(25))
            assert len(p) == 25
            n += 1
    return f"{n} pipelines loaded and predicted"


def reproduces_training_predictions():
    saved = pd.read_csv(R / "test_predictions.csv", dtype={"patient_id": str})
    assert (saved.patient_id.values == te.patient_id.values).all()
    p = model.predict(X_te)
    assert (p == saved.two_stage.values).all(), "two-stage predictions differ"
    assert np.allclose(model.risk(X_te), saved.risk.values), "risk scores differ"
    assert (np.asarray(flat.predict(X_te)) == saved.flat.values).all(), "flat predictions differ"
    return f"{len(p)} test patients: identical predictions and risk scores"


def reproduces_metrics():
    final = pd.read_csv(R / "final_comparison.csv", index_col=0)
    name = [i for i in final.index if i.startswith("Two-stage")][0]
    m = ev.multiclass_metrics(y_te.values, model.predict(X_te), n_classes=4)
    assert abs(m["macro_f1"] - final.loc[name, "macro_f1"]) < 1e-9
    return f"two-stage test macro-F1 {m['macro_f1']:.4f} matches final_comparison.csv"


EXAMPLES = {
    "clear hypothyroid (TSH 60, low T4)": dict(age=58, sex="F", query_hypothyroid=1, TSH=60.0, T3=0.9, TT4=40.0, T4U=0.9, FTI=44.0),
    "clear hyperthyroid (TSH 0.01, high T3/T4)": dict(age=35, sex="F", query_hyperthyroid=1, TSH=0.01, T3=5.5, TT4=210.0, T4U=1.15, FTI=183.0),
    "typical normal": dict(age=45, sex="M", TSH=1.4, T3=2.0, TT4=100.0, T4U=0.95, FTI=105.0),
    "only TSH measured (others missing)": dict(age=60, sex="F", TSH=12.0),
    "no lab tests at all": dict(age=40, sex="F"),
    "FTI missing but TT4 & T4U present": dict(age=50, sex="M", TSH=1.2, T3=1.9, TT4=95.0, T4U=0.9),
    "unseen referral source + impossible age": dict(age=455, sex="unknown", referral_source="NEWCLINIC", TSH=2.0, TT4=110.0),
}


def sample_inputs():
    out = []
    for name, rec in EXAMPLES.items():
        X = patient_frame(rec)
        d = model.predict_details(X).iloc[0]
        assert 0 <= d.risk <= 1 and np.isfinite([d[f"p_{c}"] for c in config.STAGE2_NAMES]).all()
        out.append(f"{name}: {d.prediction} (risk {d.risk:.2f})")
    lines.extend(["      " + o for o in out])
    hypo = model.predict(patient_frame(EXAMPLES["clear hypothyroid (TSH 60, low T4)"]))[0]
    hyper = model.predict(patient_frame(EXAMPLES["clear hyperthyroid (TSH 0.01, high T3/T4)"]))[0]
    norm = model.predict(patient_frame(EXAMPLES["typical normal"]))[0]
    assert (hypo, hyper, norm) == (1, 2, 0), f"textbook cases predicted {hypo, hyper, norm}"
    return f"{len(EXAMPLES)} inputs OK; textbook hypo/hyper/normal predicted correctly"


def every_class():
    p = model.predict(X_te)
    rows = []
    for c, name in enumerate(config.CLASS_NAMES):
        n_pred = int((p == c).sum())
        rec = float(((p == c) & (y_te.values == c)).sum() / max((y_te.values == c).sum(), 1))
        assert n_pred > 0, f"{name} never predicted"
        rows.append(f"{name}: predicted {n_pred}x, recall {rec:.3f}")
    return "; ".join(rows)


def app_path_equals_dataset_path():
    p_data = model.predict(X_te)
    idx = np.random.RandomState(0).choice(len(X_te), 60, replace=False)
    for i in idx:
        row = X_te.iloc[i].to_dict()
        rec = {k: (None if (isinstance(v, float) and np.isnan(v)) else v) for k, v in row.items()}
        p = model.predict(patient_frame(rec))[0]
        assert p == p_data[i], f"patient {i}: app path {p} vs dataset path {p_data[i]}"
    return f"{len(idx)} random test patients give identical predictions through the app input path"


if __name__ == "__main__":
    print(f"Final system: Stage 1 = {meta['stage1_model']}, Stage 2 = {meta['stage2_model']}, "
          f"threshold {meta['threshold']['threshold']:.3f}\n")
    for name, fn in [("1. output files exist", files_exist), ("2. all 30 saved pipelines load & predict", all_saved_models),
                     ("3. saved model reproduces training-time test predictions", reproduces_training_predictions),
                     ("4. saved metrics reproduced", reproduces_metrics), ("5. valid / missing / odd inputs", sample_inputs),
                     ("6. every target class is predicted", every_class),
                     ("7. app input path == dataset path", app_path_equals_dataset_path)]:
        check(name, fn)
    (R / "verification_report.txt").write_text("\n".join(lines) + f"\n\n{len(failures)} failure(s)\n")
    print(f"\n{len(failures)} failure(s). Report: results/verification_report.txt")
    sys.exit(1 if failures else 0)
