# Preprocessing report

Source: `results/preprocessing_results.csv`, `results/preprocessing_decisions.csv`, figures in `figures/preprocessing/`.

## How the experiments were run
* **Data:** training set only (6,070 patients). Stratified 5-fold CV; the whole preprocessing pipeline is re-fitted
  inside every training fold (`src/model_training.py`).
* **Profiles and representatives:** the *scaled profile* (Logistic Regression, KNN, SVM, Gaussian NB) is judged on
  Logistic Regression + KNN; the *tree profile* (Decision Tree, Random Forest, Extra Trees, AdaBoost, XGBoost,
  LightGBM) on LightGBM + Random Forest. The score of an option = mean over the two representatives.
* **One factor at a time:** every option is compared against the same simple starting point (scaled profile: median
  imputation + StandardScaler; tree profile: **blanks left in place** + no scaler; both: indicators on, FTI recompute on,
  features on, no outlier treatment, no transform, no selection, no resampling). Testing order therefore cannot change the result.
* **Missing-value rule:** never invent a lab value when the model can read blanks. Decision Tree, Random Forest,
  Extra Trees, XGBoost and LightGBM read blanks; Logistic Regression, KNN, SVM, Gaussian NB, AdaBoost and SMOTE cannot,
  so they get mean filling (`config.READS_BLANKS`, `model_training.resolve_prep`).
* **Metric:** Stage-1 PR-AUC (the screening decision); class imbalance is decided separately per task
  (Stage 1 PR-AUC, Stage 2 and flat macro-F1).
* **Decision rule:** the simplest option whose mean score is within one fold-standard-deviation of the best.
  Differences smaller than the fold-to-fold noise are not evidence.

## Results (Stage-1 PR-AUC, mean of the two representatives)

| Factor | Scaled profile | Tree profile | Decision |
|---|---|---|---|
| **Missing values** | mean 0.757 · median 0.756 · KNN 0.735 · iterative 0.744 (cannot read blanks) | **leave blank 0.972** · mean 0.970 · median 0.970 · KNN 0.968 · iterative 0.968 | **mean** (scaled: simplest within noise) / **leave blank** (trees: project rule, and the best score) |
| **Missing-test indicators** | off 0.759 · on 0.756 | off 0.973 · on 0.972 | **kept** (brief requirement; with blanks the trees already see "not measured", so the flags are now nearly redundant) |
| **FTI recompute** | off 0.757 · on 0.756 | off 0.971 · on 0.972 | **on** (exact formula; matters when a user omits FTI) |
| **Feature engineering** | off 0.734 · **on 0.756** | off 0.974 · on 0.972 | **on** (+0.022 for the scaled models; trees learn shapes themselves) |
| **Scaling** | standard 0.756 · minmax 0.697 · **robust 0.804** | none 0.972 · standard 0.972 | **Robust** (scaled) / **none** (trees: no effect, as theory predicts) |
| **Outliers** | none 0.756 · IQR clip 0.764 · winsorize 0.768 | none 0.972 · IQR 0.972 · winsorize 0.972 | **none** (gain within noise) |
| **Transform** | none 0.756 · log 0.750 · Yeo-Johnson 0.759 | none 0.972 · log 0.972 · YJ 0.972 | **none** |
| **Feature selection** | none 0.756 · MI 0.795 · ANOVA 0.742 · χ² 0.593 · RFE 0.775 · L1 0.807 · RF 0.771 · consensus 0.794 | none **0.972** · MI 0.966 · ANOVA 0.865 · χ² 0.657 · RFE 0.959 · L1 0.970 · RF 0.971 · consensus 0.971 | **mutual information** (scaled) / **none** (trees) |

**Class imbalance** (on the final configuration):

| Task | Scaled profile (none / weights / SMOTE) | Tree profile (none / weights / SMOTE) | Decision |
|---|---|---|---|
| Stage 1 (PR-AUC) | 0.811 / 0.810 / 0.806 | 0.972 / 0.968 / 0.959 | none |
| Stage 2 (macro-F1) | 0.888 / 0.882 / 0.879 | 0.953 / 0.957 / 0.944 | none (weights +0.004, within noise ±0.011) |
| Flat (macro-F1) | 0.747 / 0.740 / 0.743 | 0.905 / 0.903 / 0.894 | none |

## Interpretation
* **Missing values.** For the tree models, leaving blanks beat every way of filling them (0.972 vs 0.968-0.970). A filled
  value is a guess presented to the model as if it had been measured; a blank lets each tree split learn, from real
  patients who also skipped the test, where such a patient belongs. It also keeps explanations honest: a SHAP bar can say
  "T3 not done" instead of attributing the prediction to an invented T3. For the scaled models, which cannot read blanks,
  mean filling was as good as KNN or iterative filling, because the missing-test indicators already tell the model that
  the value was not measured.
* **Missingness is informative.** Chi-square tests show missingness depends on the class for TSH (p ≈ 10⁻¹³), T3,
  TT4, T4U and FTI (all p < 0.05), but not for age or sex. T3 is missing for 26.8 % of training patients, mostly
  normal ones, because doctors order T3 when they suspect a problem.
* **Scaling.** RobustScaler (median / IQR) beat StandardScaler by 0.048, mainly through KNN: TSH reaches 530 mIU/L,
  and mean/standard-deviation scaling lets those values dominate distances. MinMax was worst, because one extreme
  value squeezes everyone else into a tiny range. Trees are unaffected by any monotone rescaling.
* **Outliers are signal.** 92 % of TSH "IQR outliers" and 93 % of TT4 outliers are abnormal patients (overall abnormal
  rate 24.8 %). Deleting them would delete the disease. Values were never removed; capping was tested and not needed.
* **Feature selection** helps distance models (KNN: 0.80 → 0.88 with mutual information) by removing dimensions that
  dilute distances; trees choose their own splits and lose a little information with any filter. χ² was clearly
  worst: it suits counts and is distorted by min-max scaling of heavy-tailed labs.
* **Imbalance.** PR-AUC measures ranking, which reweighting barely changes; SMOTE slightly hurt every task (synthetic
  patients blur class borders), and it needs complete rows, so it would force us to fill in blanks. The precision/recall trade-off is controlled transparently by the Stage-1 threshold.

## Combined check (final configuration vs starting point)
| Task | Model | Start | Final |
|---|---|---|---|
| Stage 1 | Logistic Regression | 0.715 | 0.711 |
| Stage 1 | KNN | 0.798 | **0.910** |
| Stage 1 | LightGBM | 0.978 | 0.978 |
| Stage 1 | Random Forest | 0.966 | 0.966 |
| Stage 2 | Logistic Regression | 0.909 | 0.878 |
| Stage 2 | KNN | 0.834 | 0.898 |
| Stage 2 | LightGBM | 0.957 | 0.957 |
| Stage 2 | Random Forest | 0.949 | 0.949 |

The combination helps KNN a lot. For the tree models the final configuration *is* the starting point (blanks left in
place, no scaling, no selection), so their scores are identical. **Honest caveat:** for Logistic Regression in Stage 2
it is worse (0.909 → 0.878), because the scaled-profile choices (robust scaling + mutual-information selection) were
made on Stage 1 and the 15 selected features suit screening better than typing. Per-stage preprocessing selection is
listed as future work.

## Leakage demonstration (`results/leakage_demo.csv`)
| Experiment (LightGBM, Stage 1) | PR-AUC | Precision | Recall |
|---|---|---|---|
| Correct: preprocessing + SMOTE inside each training fold | 0.973 | 0.897 | 0.932 |
| **Leaky:** SMOTE applied before the CV split | 0.994 | 0.964 | 0.963 |

SMOTE creates synthetic patients by interpolating between real ones; done before splitting, near-copies of
validation patients end up in training, and every metric is inflated. (SMOTE needs complete rows, so both
versions of this demonstration use mean filling.)

## Final configuration (saved in `results/final_preprocessing_config.json`)
Scaled profile: mean filling (these models cannot read blanks), indicators, FTI recompute, clinical features, no
outlier treatment, no transform, RobustScaler, mutual-information selection (k = 15), no resampling.
Tree profile: **missing values left blank**, indicators, FTI recompute, clinical features, no outlier treatment, no
transform, **no scaler and no feature selection**, no resampling. AdaBoost, the one tree-profile model that cannot read
blanks, gets mean filling.
