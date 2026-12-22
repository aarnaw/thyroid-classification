# Methodology

## 1. Execution flow (what `python train.py` does)
```
data      load_raw → validate (31 columns, 9,172 rows) → clean_dataset (row-wise rules) → save
          → stratified 80/20 split (seed 42) → EDA on the TRAINING split only
prep      one-factor-at-a-time CV experiments → decisions (simplest within 1 std) → final_preprocessing_config.json
          → leakage demonstration
stage1    10 baselines (5-fold CV) → Optuna: 12 trials each, +28 for the top 3 → re-score all 10 on FRESH folds
          → select best PR-AUC → fit all 10 on full training data → report (not select on) test scores → save
stage2    same, on abnormal training patients only, macro-F1
flat      same for a 4-class model; Optuna for the top 3 (40 trials each)
final     calibration comparison on Stage-1 OOF predictions → threshold (max recall s.t. precision ≥ 0.85)
          → assemble TwoStageModel → FIRST evaluation of the final systems on the test set → save
explain   SHAP (TreeExplainer for tree models, permutation explainer for the others; both selected
          stages are XGBoost, so both use the exact TreeExplainer) + permutation importance
fairness  group metrics by sex and age group on the test set
```
`evaluate.py` then reloads everything in a fresh process and runs 7 verification checks.

## 2. Leakage controls
| Rule | Where it is enforced |
|---|---|
| Split before fitting anything data-dependent | `train.step_data` creates the split; cleaning rules are row-wise only |
| Stratified split and stratified CV | `train_test_split(stratify=…)`, `StratifiedKFold` |
| Imputer, encoder, outlier fences, transforms, scaler, feature selection fitted per fold | `model_training.FoldCache` calls `fit_transform` on the training fold only |
| SMOTE only on training folds | applied after preprocessing inside the fold loop / imblearn `Pipeline` |
| No invented lab values where avoidable | `config.READS_BLANKS` + `model_training.resolve_prep`: blanks stay blank for the 5 models that read them; mean filling (fitted per fold) only for the other 5 and for SMOTE |
| No tuning on test data | Optuna objective uses CV on training data only |
| Calibration & threshold from out-of-fold predictions | `calibration.py`, OOF scores from `cv_evaluate` |
| Test set used once for the final systems | `train.step_final` |
| Same preprocessing at prediction time | the saved pipelines contain their fitted preprocessing; `evaluate.py` check 3 and 7 |

The per-fold cache stores each fold's fitted preprocessing output so that the ten algorithms and all Optuna trials reuse
it. It produces exactly the numbers an imblearn `Pipeline` inside `cross_validate` would, just faster.

## 3. Metrics
* **Stage 1:** PR-AUC (primary: focuses on the abnormal minority, threshold-free), ROC-AUC, accuracy, precision,
  recall, F1, balanced accuracy, MCC.
* **Stage 2 / flat / end-to-end:** macro-F1 (primary: every class counts equally), accuracy, macro precision/recall,
  weighted-F1, balanced accuracy, MCC, one-vs-rest macro ROC-AUC and PR-AUC.
* **Calibration:** Brier score, log-loss, expected calibration error (ECE).
* **Uncertainty:** fold standard deviations; 1,000-sample bootstrap 95 % CIs on the test set; McNemar's exact test.
* **Efficiency:** mean training time per fold and prediction time per 1,000 patients.

## 4. Two ways to evaluate Stage 2
1. **Independently:** on the *true* abnormal patients (what Stage 2 can do when Stage 1 is perfect): test macro-F1 0.923.
2. **End-to-end:** Stage 1's predictions decide who reaches Stage 2; Stage-1 misses become "Normal" and Stage-1 false
   alarms are forced into some disorder: test macro-F1 0.873. The difference is **error propagation**.

## 5. Calibration and threshold (medical reasoning)
A missed thyroid disorder (false negative) can leave a treatable disease untreated for years; a false alarm costs a
follow-up blood test and some worry. So we **maximise recall**, but with a **precision floor of 85 %** so that at
least 85 of every 100 alarms are real and clinicians keep trusting the tool. The threshold is chosen on out-of-fold
training predictions (each patient scored by a model that never saw them), never on the test set.

## 6. Missing values and required inputs
Missing lab tests are common (T3 is missing for 27 % of training patients), and *which* tests were ordered depends on
the diagnosis. Two rules follow:
* **Never invent a lab value when the model can work without it.** Tree models read blanks and learn where such
  patients belong from real patients who also skipped the test. Only models that cannot read blanks (and SMOTE) get
  mean filling. In the imputation experiment, leaving blanks also scored best for the tree models.
* **Require what the model cannot do without.** The app requires age (missing for 0.07 % of training patients, so the
  model has no experience without it) and TSH (without it, test-set screening recall fell to 0.88 and precision to
  0.48; with it, 1.00 and 0.87; `results/required_inputs.json`). Other tests are optional; values outside the 1st-99th
  training percentile and FTI values inconsistent with TT4 ÷ T4U trigger warnings.

## 7. Reproducibility
One seed (42) for the split, CV folds, every model, Optuna's TPE sampler, SMOTE and the imputers. Library versions are
pinned in `requirements.txt`. The fresh-fold re-scoring uses seed 43. All outputs are regenerated by `train.py`.

## 8. Differences from the reference project
The reference project (older course project) used 4 model families, a different module layout and a single notebook.
This project was written from scratch: ten algorithms per stage, two preprocessing profiles, OFAT experiments with a
combined check, Optuna for every algorithm, fresh-fold re-scoring, calibration-method comparison, independent and
end-to-end Stage-2 evaluation, group FPR/FNR/selection-rate fairness metrics, a 6-page app and a verification script.
Shared ideas (scope rule by treatment flags, `_measured` indicators, the clinical features named in the brief,
precision-floor threshold) are standard choices required by the project brief. This merged version also adopts the
reference project's no-invented-values rule (blanks kept for models that read them) and its app input rules (required
age and TSH, range and consistency warnings, "(not done)" labels in the explanations).
