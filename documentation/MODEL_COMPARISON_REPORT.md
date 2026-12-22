# Model comparison report

Sources: `results/stage1_results.csv`, `stage2_results.csv`, `flat_results.csv`, `*_baseline_cv.csv`,
`*_tuning_summary.csv`, `final_comparison.csv`, `mcnemar_tests.csv`, `classification_reports.txt`.
"CV" = 5-fold CV on the training set with a fresh fold split after tuning. "Test" = held-out test set, reported only.

## 1. Baseline vs tuned (CV, primary metric)
| Algorithm | Stage 1 PR-AUC baseline → tuned | Stage 2 macro-F1 baseline → tuned | Flat macro-F1 baseline → tuned |
|---|---|---|---|
| XGBoost | 0.965 → 0.982 | 0.951 → 0.965 | 0.908 → 0.916 |
| LightGBM | 0.978 → 0.982 | 0.957 → 0.960 | 0.908 → 0.916 |
| Random Forest | 0.966 → 0.981 | 0.949 → 0.953 | 0.901 → 0.907 (not tuned) |
| AdaBoost | 0.878 → 0.963 | 0.884 → 0.958 | 0.737 → 0.759 (not tuned) |
| Decision Tree | 0.936 → 0.961 | 0.917 → 0.934 | 0.901 → 0.901 (not tuned) |
| Extra Trees | 0.908 → 0.955 | 0.936 → 0.952 | 0.823 → 0.823 (not tuned) |
| K-Nearest Neighbors | 0.910 → 0.912 | 0.898 → 0.929 | 0.809 → 0.814 (not tuned) |
| Support Vector Machine | 0.867 → 0.900 | 0.883 → 0.889 | 0.758 → 0.760 (not tuned) |
| Gaussian Naive Bayes | 0.753 → 0.781 | 0.698 → 0.829 | 0.563 → 0.479 (not tuned) |
| Logistic Regression | 0.711 → 0.712 | 0.878 → 0.880 | 0.685 → 0.687 (not tuned) |

"Tuned" values are re-scored on fresh folds, so differences of ±0.01 from the baseline column (scored on the tuning
folds) are partly fold noise. If no trial beat the baseline on the tuning folds, the defaults were kept (in this run:
the flat Decision Tree). The biggest tuning gains were for AdaBoost (deeper base trees, Stage 1 +0.085, Stage 2 +0.074),
Extra Trees (Stage 1 +0.047) and Gaussian NB in Stage 2 (+0.131 by larger variance smoothing). Already strong boosters gained little: **good preprocessing and
the right algorithm family matter more than tuning.**

## 2. Algorithm-specific findings
* **Logistic Regression** is the weakest Stage-1 model (PR-AUC 0.71): the abnormal class includes "Other" patients whose
  labs sit inside normal ranges, which no single linear boundary separates. (The reference project found the same, 0.69.)
* **Gaussian NB** is fast but assumes independent features; FTI = TT4/T4U makes that assumption plainly false. Its flat
  4-class score varies hugely between folds (± 0.137).
* **KNN** gained the most from preprocessing (robust scaling + mutual-information selection: 0.80 → 0.91 PR-AUC).
* **SVM** (best: RBF kernel) sits between the linear models and the tree ensembles.
* **Decision Tree** alone reaches 0.961 PR-AUC: thyroid disease is largely threshold logic on TSH/T3/T4.
* **Ensembles** (RF, XGBoost, LightGBM) tie at the top of Stage 1; boosting (XGBoost, LightGBM, AdaBoost) leads Stage 2.
* **Missing values:** the five algorithms that read blanks were trained with missing tests left blank; the other five
  with mean filling. Leaving blanks was the best imputation option for the tree models (see the preprocessing report).

## 3. Selected models and why
| Task | Selected | CV score | Statistically tied (within 1 std) | Reason |
|---|---|---|---|---|
| Stage 1 | **XGBoost** | PR-AUC 0.982 ± 0.003 | LightGBM, Random Forest | highest mean; also fastest of the three (0.26 s/fold, 15 ms per 1,000 predictions vs 30 ms for LightGBM and 375 ms for RF) |
| Stage 2 | **XGBoost** | macro-F1 0.965 ± 0.009 | LightGBM, AdaBoost | highest mean macro-F1 |
| Flat | **LightGBM** | macro-F1 0.916 ± 0.007 | XGBoost | highest mean macro-F1 |

Ranking never used accuracy alone; on the test set, the flat model has the highest accuracy (0.947) yet misses 31 abnormal patients.

## 4. Final comparison (test set)
| System | Macro-F1 | 95 % CI | Accuracy | Balanced acc. | MCC | Missed abnormal | False alarms |
|---|---|---|---|---|---|---|---|
| Dummy | 0.215 | [0.211, 0.218] | 0.752 | 0.250 | 0.000 | 376 | 0 |
| Clinical TSH rule | 0.433 | [0.412, 0.454] | 0.682 | 0.626 | 0.341 | 156 | 260 |
| Flat LightGBM | 0.873 | [0.839, 0.904] | 0.947 | 0.871 | **0.870** | 31 | **36** |
| **Two-stage XGBoost → XGBoost** | **0.873** | [0.841, 0.902] | 0.931 | **0.908** | 0.851 | **4** | 83 |

Per-class (test):
| Class | Two-stage precision / recall / F1 | Flat precision / recall / F1 |
|---|---|---|
| Normal | 0.996 / 0.927 / 0.961 | 0.973 / 0.968 / 0.971 |
| Hypothyroid | 0.938 / 0.992 / 0.964 | 0.953 / 0.992 / 0.972 |
| Hyperthyroid | 0.744 / 0.762 / 0.753 | 0.737 / 0.667 / 0.700 |
| Other | 0.713 / 0.953 / 0.815 | 0.842 / 0.858 / 0.850 |

**Conclusion.** The two architectures have the same macro-F1 (0.873 each). The two-stage system has much higher recall
(abnormal patients caught 98.9 % vs 91.8 %, hyperthyroid recall 0.76 vs 0.67) and balanced accuracy; the flat model
has fewer false alarms and higher MCC, and McNemar's test (48 vs 25 discordant, p = 0.0095) says it gets more
individual patients exactly right. For a **screening** purpose the two-stage system is preferable; it also gives a
calibrated, tunable risk score. If false alarms were expensive, the flat model (or a higher threshold) would be chosen.

## 5. Generalisation notes
* Stage-1 learning curve: validation PR-AUC rises 0.906 → 0.981 from 728 to 4,856 training patients and is still
  rising, with training score ≈ 1.0. **More data would still help** (variance-limited, not bias-limited).
* CV is optimistic relative to test (flat 0.916 vs 0.873; Stage 2 0.965 vs 0.923) because hyper-parameters were
  selected on the training data; nested CV would quantify this. The test set (1,518 patients, 42 hyperthyroid) is
  itself noisy, as the CIs show.
* Stage-1 test precision at the chosen threshold was 0.818, below the 0.85 floor that held out-of-fold (0.858).
