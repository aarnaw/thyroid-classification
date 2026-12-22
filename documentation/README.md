# Thyroid Disease Prediction and Classification Using 10 Machine Learning Algorithms

A two-stage machine-learning system that **screens** a patient as *Normal* or *Abnormal* and then **classifies** the
abnormality as *Hypothyroid*, *Hyperthyroid* or *Other*, built on the UCI Thyroid Disease dataset (`thyroid0387`,
Garvan Institute). Ten algorithms are compared at every stage, the two-stage design is compared with a flat 4-class
classifier, and the whole pipeline is leakage-free, tuned with Optuna, calibrated, explained with SHAP and checked
for fairness. **No patient lab values are invented:** missing tests stay blank for every model that can read blanks.

> **Academic demonstration only. Not clinically validated, and not a substitute for professional medical diagnosis.**

All numbers in this document come from `results/` and were produced by `python train.py` (seed 42).

---

## What changed in this version
This version merges the 10-algorithm project with the earlier course project's missing-value and input rules:

| Change | Before | Now |
|---|---|---|
| Missing lab values | mean imputation for every algorithm | **left blank** for the 5 algorithms that can read blanks (Decision Tree, Random Forest, Extra Trees, XGBoost, LightGBM); mean filling only for Logistic Regression, KNN, SVM, Gaussian NB, AdaBoost and for SMOTE |
| Imputation experiment | mean / median / KNN / iterative | **"none" (leave blank) added** for the tree profile: it scored best of the five options |
| Engineered features | computed from filled values | a feature built from a blank stays blank (no TSH → no `TSH_category`) |
| App inputs | nothing required; age defaulted to 50 | **age and TSH required**; warnings for values outside the training range and for impossible FTI combinations; skipped tests labelled "(not done)" in the explanations |
| Final system | XGBoost → AdaBoost (Stage 2 mean-filled) | **XGBoost → XGBoost**: neither stage fills in any value |

Effect on the held-out test set: essentially unchanged overall (macro-F1 0.876 → 0.873, within noise), with one
fewer missed patient (5 → 4) and three fewer false alarms (86 → 83). Cross-validation improved slightly (Stage 1
PR-AUC 0.980 → 0.982; Stage 2 macro-F1 0.958 → 0.965). The main gain is honesty: the system never makes up a lab value.

## 1. Problem statement
Thyroid disorders are common and usually diagnosed from blood tests (TSH, T3, T4). A screening model must
(1) catch as many abnormal patients as possible (**high recall**) without (2) flooding clinicians with false alarms
(**precision ≥ 85 %**), and (3) say *which* disorder is likely. The classes are very imbalanced (75 % normal), so
accuracy alone is meaningless: a model that always says "Normal" is 75 % accurate and useless.

## 2. Dataset
| | |
|---|---|
| Source | UCI Machine Learning Repository, Thyroid Disease, `thyroid0387` (Garvan Institute, Sydney, 1984-87); Kaggle CSV export `thyroidDF.csv` |
| Records | 9,172 (matches the UCI documentation) |
| Columns | 31: age, sex, 10 medical-history flags, 4 treatment flags, 6 lab tests (TSH, T3, TT4, T4U, FTI, TBG) each with a `_measured` flag, referral source, diagnosis code, patient id |
| Target | letter-coded diagnosis → 4 functional classes |

**Label mapping** (`src/data_cleaning.py: diagnosis_to_class`): `-` → Normal; A-D → Hyperthyroid; E-H → Hypothyroid;
I, J, K, R, S, T → Other; L-Q describe *treatment status*. `X|Y` = "consistent with X, more likely Y" → Y.
Multi-letter codes: the thyroid-function finding (hypo/hyper) wins.

## 3. Data cleaning (row-wise rules only; nothing learned → safe before the split)
| Step | Records |
|---|---|
| Raw file | 9,172 |
| Remove patients on thyroid treatment (on_thyroxine, on_antithyroid_meds, I131_treatment, thyroid_surgery = t), decided by **treatment history, not label** | −1,563 → 7,609 |
| Remove untreated records whose label is a treatment-status code (L, O): self-contradictory, target unmappable | −12 → 7,597 |
| Remove exact duplicates (all fields except patient_id) | −9 → **7,588** |
| Impossible ages (455, 65,511, 65,512, 65,526) → missing (left blank for models that read blanks) | 4 values |
| Pregnant with missing sex → female (logical deduction) | 4 values |
| `_measured` flags vs values: 0 mismatches → kept as exact missing-test indicators | |
| Dropped: TBG (96 % missing), the 4 now-constant treatment flags, patient_id (identifier) | |

**Final classes:** Normal 5,707 (75.2 %), Other 1,056 (13.9 %), Hypothyroid 613 (8.1 %), Hyperthyroid 212 (2.8 %).
**Split:** stratified 80/20 → 6,070 training / 1,518 test patients (identical class shares).

## 4. Preprocessing (details: `documentation/PREPROCESSING_REPORT.md`)
Pipeline order (`src/preprocessing.py`), every learned step fitted inside each CV training fold:
`FTI = TT4/T4U recompute → missing values (blank, or mean for models that cannot read blanks) + one-hot/binary
encoding → clinical features → outlier handling → skew transform → scaling → feature selection → (SMOTE) → model`.

**Missing values: the project rule.** Never invent a patient's lab values when the model can work without them.
Five algorithms read blanks directly: during training each tree split learns which branch a patient with a missing
value should follow, learned from the real patients who also skipped that test. The rule lives in
`config.READS_BLANKS` and `model_training.resolve_prep`. The other five algorithms and SMOTE need complete rows, so
for them (and only them) blanks are filled with the training mean.

Two **profiles** (algorithms need different things):

| | Scaled profile (LR, KNN, SVM, Gaussian NB) | Tree profile (DT, RF, ET, AdaBoost, XGBoost, LightGBM) |
|---|---|---|
| Missing values | mean filling (these models cannot read blanks) | **left blank** (AdaBoost: mean filling, it cannot read blanks) |
| Missing-test indicators | kept | kept |
| FTI recompute / clinical features | yes / yes | yes / yes |
| Outliers | none (not deleted, not capped) | none |
| Transform | none | none |
| Scaling | **RobustScaler** | none |
| Feature selection | **mutual information (top 15)** | none |
| Class imbalance | none (Stage 1, Stage 2, flat) | none (Stage 1, Stage 2, flat) |

Each evidence-based choice was the simplest option within one fold standard deviation of the best CV score. For
the tree profile, leaving blanks was also the **best-scoring** imputation option (Stage-1 PR-AUC 0.972 vs 0.970
mean, 0.970 median, 0.968 KNN, 0.968 iterative).

**Required inputs in the app (evidence, test set):** with TSH, the two-stage system caught
100% of abnormal patients at 87% precision;
without TSH only 88% at 48% precision
(34 abnormal of 154 patients without TSH). Age is missing for
0.07% of training patients, so the model has no experience without it. Both are therefore
required (`results/required_inputs.json`).

## 5. Feature engineering (`src/feature_engineering.py`)
| Feature | Formula | Why |
|---|---|---|
| FTI (recomputed) | TT4 / T4U when FTI missing | exact definition beats a guess |
| T3_TT4_ratio | T3 / TT4 | T3-dominant hyperthyroidism; low-T3 illness |
| TSH_category | −1 if TSH < 0.4, +1 if > 4.0, else 0 | the clinician's first rule |
| TSH_log_dev | max(ln(TSH/4),0) + max(ln(0.4/TSH),0) | distance outside the normal range, either direction; linearises the U-shape |
| age_group | 0: <20, 1: 20-39, 2: 40-59, 3: 60+ | prevalence varies with age; fairness grouping |
| n_tests_ordered | Σ `_measured` flags | doctor's level of suspicion |
| n_queries | query_hypo + query_hyper + query_on_thyroxine | recorded suspicions |
| n_risk_flags | goitre + tumor + hypopituitary + psych + lithium + sick | other relevant conditions |

None uses the target. All are row-wise formulas, and a feature built from a blank value stays blank.

## 6. The ten algorithms (`src/model_definitions.py`)
Logistic Regression · Decision Tree · Random Forest · Extra Trees · KNN · SVM · Gaussian Naive Bayes · AdaBoost ·
XGBoost · LightGBM. Hyper-parameter variants and reuse across stages do not count as extra algorithms.

## 7. Two-stage architecture
```
patient → [Stage 1: XGBoost, Normal vs Abnormal] → isotonic calibration → risk ≥ 0.200 ?
            no  → Normal
            yes → [Stage 2: XGBoost, trained on abnormal patients only] → Hypothyroid | Hyperthyroid | Other
```
Both stages read blanks, so the final system never fills in a missing lab value. Compared against a
**flat 4-class LightGBM** trained on the same data with the same tuning budget.

## 8. Hyper-parameter tuning (Optuna, TPE sampler)
Every algorithm: 12 trials (its algorithm-specific study). The 3 best baselines per task: +28 trials (40 total).
Objective: mean 5-fold CV score on training data (Stage 1 PR-AUC; Stage 2 and flat macro-F1). Tuned models were
then **re-scored on a fresh fold split** to reduce selection optimism. Best parameters: `results/best_parameters.json`.

## 9. Results

### Stage 1, Normal vs Abnormal (CV on training, fresh folds; ranked by PR-AUC)
| Algorithm | PR-AUC | ROC-AUC | Recall@0.5 | Precision@0.5 | MCC | Fit (s/fold) |
|---|---|---|---|---|---|---|
| **XGBoost** | **0.982 ± 0.003** | 0.994 | 0.912 | 0.939 | 0.901 | 0.26 |
| LightGBM | 0.982 ± 0.004 | 0.994 | 0.926 | 0.924 | 0.900 | 0.53 |
| Random Forest | 0.981 ± 0.004 | 0.994 | 0.903 | 0.941 | 0.897 | 3.46 |
| AdaBoost | 0.963 ± 0.011 | 0.990 | 0.901 | 0.918 | 0.880 | 4.60 |
| Decision Tree | 0.961 ± 0.008 | 0.987 | 0.892 | 0.924 | 0.878 | 0.04 |
| Extra Trees | 0.955 ± 0.005 | 0.985 | 0.791 | 0.928 | 0.816 | 2.32 |
| K-Nearest Neighbors | 0.912 ± 0.014 | 0.969 | 0.715 | 0.901 | 0.748 | 0.01 |
| Support Vector Machine | 0.900 ± 0.014 | 0.968 | 0.862 | 0.841 | 0.802 | 0.37 |
| Gaussian Naive Bayes | 0.781 ± 0.018 | 0.912 | 0.407 | 0.827 | 0.500 | 0.00 |
| Logistic Regression | 0.712 ± 0.026 | 0.822 | 0.434 | 0.837 | 0.524 | 1.93 |

### Stage 2, type of abnormality (abnormal patients only; ranked by macro-F1)
| Algorithm | Macro-F1 | Balanced acc. | MCC | ROC-AUC (OvR) | Fit (s/fold) |
|---|---|---|---|---|---|
| **XGBoost** | **0.965 ± 0.009** | 0.958 | 0.965 | 0.997 | 0.22 |
| LightGBM | 0.960 ± 0.011 | 0.958 | 0.959 | 0.997 | 0.74 |
| AdaBoost | 0.958 ± 0.008 | 0.959 | 0.958 | 0.995 | 1.67 |
| Random Forest | 0.953 ± 0.010 | 0.945 | 0.952 | 0.997 | 1.01 |
| Extra Trees | 0.952 ± 0.010 | 0.950 | 0.950 | 0.996 | 0.86 |
| Decision Tree | 0.934 ± 0.022 | 0.931 | 0.934 | 0.972 | 0.01 |
| K-Nearest Neighbors | 0.929 ± 0.009 | 0.929 | 0.908 | 0.985 | 0.00 |
| Support Vector Machine | 0.889 ± 0.013 | 0.889 | 0.855 | 0.974 | 0.02 |
| Logistic Regression | 0.880 ± 0.022 | 0.876 | 0.839 | 0.981 | 0.02 |
| Gaussian Naive Bayes | 0.829 ± 0.027 | 0.869 | 0.771 | 0.960 | 0.00 |

### Final systems on the untouched test set (1,518 patients, 376 abnormal)
| System | Macro-F1 (95 % CI) | Balanced acc. | MCC | Screening recall | Screening precision | Missed abnormal | False alarms |
|---|---|---|---|---|---|---|---|
| Dummy (always Normal) | 0.215 | 0.250 | 0.000 | 0.000 | – | 376 | 0 |
| Clinical rule (TSH outside 0.4-4.0) | 0.433 [0.412, 0.454] | 0.626 | 0.341 | 0.585 | 0.458 | 156 | 260 |
| Flat 4-class (LightGBM) | 0.873 [0.839, 0.904] | 0.871 | 0.870 | 0.918 | 0.906 | 31 | 36 |
| **Two-stage (XGBoost -> XGBoost)** | 0.873 [0.841, 0.902] | 0.908 | 0.851 | 0.989 | 0.818 | 4 | 83 |

* **Stage 1 alone (test):** PR-AUC 0.971, ROC-AUC 0.992; at the selected threshold recall 0.989, precision 0.818.
* **Stage 2 alone on the true abnormal test patients:** macro-F1 0.923, accuracy 0.955 (Hypo F1 0.988, Hyper 0.821, Other 0.960).
* **Two-stage vs flat:** macro-F1 is tied (0.873 vs 0.873, overlapping CIs). The two-stage system misses **4**
  abnormal patients instead of 31, but raises 83 false alarms instead of 36. McNemar's test on exact-class correctness
  favours the flat model (48 vs 25 discordant patients, p = 0.0095). **Which is better depends on whether a missed
  patient or a false alarm costs more.** For screening, a miss is usually worse.
* Both ML systems far exceed the clinical TSH rule (McNemar p < 10⁻⁶⁹).

### Model selection
* **Stage 1: XGBoost**, highest mean CV PR-AUC (0.9818). LightGBM (0.9817) and Random Forest (0.9811) are within one
  standard deviation, i.e. statistically tied. XGBoost is also the fastest of the three (0.26 s/fold to train,
  15 ms per 1,000 predictions vs 30 ms for LightGBM and 375 ms for Random Forest).
* **Stage 2: XGBoost**, highest mean CV macro-F1 (0.965); LightGBM and AdaBoost are within one std. On the test set
  Extra Trees would have scored higher (0.953 vs 0.923); we did **not** switch, because choosing on the test set would
  make the test score dishonest.
* **Flat: LightGBM** (CV macro-F1 0.916; XGBoost tied at 0.916).

## 10. Calibration and threshold
On out-of-fold training predictions, isotonic regression had the lowest calibration error (cross-fitted ECE 0.005;
raw 0.008; sigmoid 0.012; Brier 0.0267 vs 0.0263 raw). Threshold rule: maximum recall subject to precision ≥ 0.85 →
**threshold 0.200** (OOF recall 0.981, precision 0.858). On the test set, precision at this threshold was 0.818,
below the 0.85 target. That shows a threshold set on training data is an estimate, not a guarantee. At the default
0.5 the test result would be 37 missed patients and 27 false alarms instead of 4 and 83.

## 11. Explainability (SHAP)
TreeExplainer (exact) for both stages, since both are XGBoost. Stage 1 relies most on **T3, TSH, TT4, FTI, T4U**,
then `T3_TT4_ratio` and `TSH_log_dev`. Stage 2 uses **TSH** for hypothyroid and "Other", **FTI and T3** for
hyperthyroid, and `TSH_log_dev` for "Other". Permutation importance on the original columns agrees (TSH and T3 dominate
Stage 1; TSH and FTI dominate Stage 2). In the app, a test that was not done is labelled "(not done)" in the
explanation, so a bar never implies that a value was entered.

## 12. Fairness (test set, Stage-1 decision of the final system)
Recall ≥ 0.979 in every sex and age group. Precision is lower for women (0.789 vs 0.871 for men), the 20-39 group
(0.738) and under-20s (0.708, only 17 abnormal patients), i.e. more false alarms there. See `results/fairness_results.csv`.

## 13. Limitations
1980s single-centre Australian data; test-ordering habits (`_measured` flags) may not transfer; "Other" is
heterogeneous and TBG had to be dropped; few hyperthyroid patients (42 in test); test precision (0.818) fell below the
0.85 target set on training data; CV scores are optimistic compared with the test set (flat: 0.916 CV vs 0.873 test)
because hyper-parameters were tuned on the same training data; preprocessing was chosen on Stage 1 and applied to
Stage 2; the app expects this dataset's units (T3 and TT4 in nmol/L), while many labs report ng/dL and µg/dL; not
clinically validated.

## 14. Installation and execution
```bash
cd Thyroid_Disease_ML_10_Models
python -m venv .venv && source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt

python train.py                     # full experiment, ~45 min on 2 CPU cores (FAST=1 for a ~10-min smoke test)
python train.py --step stage2       # or one phase: data|prep|stage1|stage2|flat|final|explain|fairness|figures
python evaluate.py                  # fresh-process verification (7 checks)
python tests/test_app.py            # headless test of every app page
python notebooks/build_notebooks.py # rebuild + execute the 4 notebooks
python run_app.py                   # Streamlit dashboard (= streamlit run app/app.py)
```
Saved models are tied to library versions; if loading fails on another machine, re-run `python train.py`.

## 15. Project structure
```
config.py  train.py  evaluate.py  run_app.py  requirements.txt
src/    data_loader, data_cleaning, eda, feature_engineering, preprocessing, preprocessing_experiments,
        model_definitions, model_training, model_evaluation, hyperparameter_tuning, calibration,
        explainability, fairness_analysis, prediction_pipeline, plotting
data/   raw/thyroidDF.csv · processed/thyroid_clean.csv, train_test_split.csv
models/ stage1/ stage2/ flat_classifier/ (10 fitted pipelines each) · final_pipeline/two_stage_model.joblib
results/ CSV/JSON tables (stage1_results.csv, stage2_results.csv, preprocessing_results.csv, final_comparison.csv,
        best_parameters.json, …) · figures/ (eda, preprocessing, model_comparison, confusion_matrices,
        calibration, explainability, fairness) · notebooks/ (4 executed) · app/ (6 pages) · documentation/
```
