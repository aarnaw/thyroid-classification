# Viva preparation

Written for someone new to these ideas. Part A explains the concepts, Part B walks through the project as you would
present it, Part C is 60 likely questions with answers. Numbers are this project's real results.

---

# Part A: Concepts, from the ground up

### 1. What is machine learning?
Instead of writing rules by hand ("if TSH > 4 then hypothyroid"), we give a program many examples with known answers
and let it **learn the rules** from the data. The result, a *model*, can then answer for new examples.

### 2. Supervised learning
Every training example has a correct answer (the **label**, here the diagnosis). The model learns a mapping
*features → label*. (Unsupervised learning has no labels, e.g. clustering.)

### 3. Classification
The label is a category, not a number. Predicting a diagnosis is classification; predicting a TSH value would be regression.

### 4. Binary classification
Two classes. **Stage 1**: Normal vs Abnormal. The model outputs a score/probability for "Abnormal" and a threshold turns
it into a yes/no.

### 5. Multiclass classification
More than two classes. **Stage 2** (Hypo / Hyper / Other) and the **flat model** (4 classes). The model outputs one
probability per class and predicts the largest.

### 6. Preprocessing
Turning raw data into clean numbers a model can use: handling missing values, encoding text categories, creating
features, scaling. Done badly, it can leak test information or destroy signal.

### 7. Missing values: leave blank, or impute?
**Imputation** replaces a missing value with an estimate: **mean / median** = the column's average / middle value (from
training data); **KNN imputation** = average of the most similar patients; **iterative imputation** = predict each
column from the others in rounds. But every imputed value is a guess shown to the model as if it had been measured.
**Tree models (Decision Tree, Random Forest, Extra Trees, XGBoost, LightGBM) can read blanks**: at each split they
learn which branch a patient with a missing value should follow, from the real patients who also skipped that test.
Our rule: **never invent a lab value when the model can work without it.** Blanks stay blank for those five; only
Logistic Regression, KNN, SVM, Gaussian NB, AdaBoost and SMOTE (which cannot read blanks) get mean filling. For the
trees, leaving blanks also scored best (PR-AUC 0.972 vs 0.970 mean, 0.968 iterative). We also keep **missing
indicators** (`TSH_measured` etc.) so every model knows a test was not done.

### 8. One-hot encoding
A category with no order (referral source: SVI, SVHC, …) becomes one 0/1 column per category. Writing SVI = 1,
SVHC = 2 would invent a fake order (SVHC "bigger" than SVI). Categories seen fewer than 20 times in training (WEST,
3 rows) are merged into an "infrequent" column, and an unseen category at prediction time is handled without crashing.
Sex (two values) becomes one 0/1 column.

### 9. Feature engineering
Creating new columns from existing ones using domain knowledge. Our key one, `TSH_log_dev`, measures how far TSH lies
**outside** the normal 0.4-4.0 range in either direction, on a log scale. A linear model cannot learn "too low *or*
too high is bad" from raw TSH; it can from this feature. Engineering raised the scaled models' PR-AUC from 0.734 to 0.756.

### 10. Feature selection
Keeping only the most useful columns. **Filter** methods score each feature alone (mutual information, ANOVA F-test,
chi-square); **wrapper** methods test subsets with a model (RFE); **embedded** methods select while training (L1 /
lasso, random-forest importance). Our **consensus** keeps a feature if ≥ 3 of the 6 methods nominate it. Result: helps
KNN (0.80 → 0.88), slightly hurts trees, so it is ON for the scaled profile (mutual information) and OFF for trees.

### 11. Feature scaling
Putting features on comparable ranges. **StandardScaler**: (x − mean) / std. **MinMaxScaler**: into [0, 1].
**RobustScaler**: (x − median) / IQR, which is not distorted by extreme values. Needed by distance (KNN), margin (SVM) and
regularised linear models; irrelevant to trees, which only compare values with thresholds. Robust won here (0.804 vs
0.756) because TSH has extreme values (up to 530).

### 12. Cross-validation (CV)
Split the training data into K = 5 parts; train on 4, validate on the 5th; rotate 5 times; average. Every patient is
validated exactly once, and the spread across folds shows how stable a score is. **Stratified** CV keeps the class
mix equal in every fold, which is important because only 2.8 % of patients are hyperthyroid.

### 13. Data leakage
Any route by which information from the validation/test data reaches training. It makes results look better than
they will be in reality. Examples: fitting the scaler on all data, choosing features using all data, **SMOTE before
splitting** (we demonstrated: PR-AUC inflated from 0.973 to 0.994), tuning on the test set, deciding who is "treated"
using the diagnosis label.

### 14. Overfitting
The model memorises training data, noise included: excellent training score, poorer validation score. Controlled by
regularisation, tree depth limits, pruning, fewer leaves, subsampling, and checked with learning curves.

### 15. Underfitting
The model is too simple to capture the pattern: poor training *and* validation scores. Logistic Regression in
Stage 1 (0.71) underfits because the abnormal class is not linearly separable.

### 16. The ten algorithms

| # | Algorithm | Mathematical intuition | Advantages | Disadvantages |
|---|---|---|---|---|
| 1 | **Logistic Regression** | p = σ(w·x + b) with σ(z) = 1/(1+e^−z); learns w by maximising likelihood with an L2/L1 penalty (C = inverse strength). Boundary w·x + b = 0 is a hyperplane. | fast, interpretable coefficients, calibrated-ish probabilities | only linear boundaries (0.71 PR-AUC here) |
| 2 | **Decision Tree** | recursively split on the feature/threshold that most reduces Gini impurity 1 − Σp_k² (or entropy −Σp_k log p_k); prune with depth, min samples, cost-complexity ccp_alpha | readable rules, no scaling needed | unstable, overfits if unpruned |
| 3 | **Random Forest** | bagging: each tree on a bootstrap sample, each split from a random subset of features (max_features); average votes → variance falls | robust, few settings, strong | larger/slower, less interpretable |
| 4 | **Extra Trees** | like RF but split thresholds drawn **at random** (and no bootstrap by default) → even less variance, faster | fast, low variance | slightly more bias |
| 5 | **KNN** | predict the majority class of the K nearest training patients by a distance (Euclidean √Σ(x_i−y_i)², Manhattan Σ\|x_i−y_i\|, Chebyshev max\|x_i−y_i\|) | simple, no training | needs scaling, slow prediction, suffers in high dimensions |
| 6 | **SVM** | maximise the margin between classes; minimise ½‖w‖² + C·Σξ_i; the RBF kernel K(x,y)=exp(−γ‖x−y‖²) allows curved boundaries | powerful on medium data | slow on big data, needs scaling, no native probabilities |
| 7 | **Gaussian Naive Bayes** | Bayes: P(c\|x) ∝ P(c)·Π_i P(x_i\|c), each P(x_i\|c) a normal distribution | extremely fast, works with little data | "naive" independence assumption (false here) |
| 8 | **AdaBoost** | sequentially train weak trees; after each, increase weights of misclassified patients; final vote weighted by each tree's accuracy | strong, focuses on hard cases | sensitive to noisy labels; slow-ish predictions; squeezed probabilities |
| 9 | **XGBoost** | gradient boosting: each tree fits the gradient of the loss of the current ensemble; regularised leaf weights (λ, α), shrinkage (learning rate), row/column subsampling | state of the art on tables, fast | many hyper-parameters |
| 10 | **LightGBM** | gradient boosting with histogram binning and **leaf-wise** growth (split the leaf with largest gain) | very fast, accurate | can overfit small data without num_leaves / min_child_samples limits |

### 17. Hyper-parameter tuning
Hyper-parameters are settings chosen *before* training (tree depth, C, K, learning rate). Tuning searches for good
values using CV scores. **Grid search** tries all combinations; **random search** samples them; **Bayesian optimisation**
uses past trials to choose promising next ones.

### 18. Optuna
A Bayesian tuning library. Its TPE sampler models which parameter values gave good vs bad scores and samples more from
the good region. We gave every algorithm 12 trials and the top three per task 40 trials. Objective: CV PR-AUC
(Stage 1) or macro-F1 (Stage 2 / flat) on training data only.

### 19. SMOTE
Synthetic Minority Over-sampling: creates artificial minority patients on the line between a real minority patient and
one of its nearest minority neighbours. Must be applied **only to training folds**. Here it never helped and was
slightly worse; it also needs complete rows, so it would force us to fill in blanks.

### 20. Class weights
Instead of new data, make errors on rare classes cost more in the loss function ("balanced": weight ∝ 1 / class
frequency). Implemented via `class_weight` or `sample_weight`; KNN has no training-time weights. It gave no gain beyond fold noise.

### 21. Confusion matrix
A table of true class (rows) vs predicted class (columns). The diagonal holds correct answers. For Stage 1: TP (abnormal,
flagged), FN (abnormal, missed), FP (normal, flagged = false alarm), TN.

### 22. Precision, recall, F1
Precision = TP / (TP + FP): of the alarms, how many are real. Recall = TP / (TP + FN): of the sick, how many we caught.
F1 = harmonic mean 2PR/(P+R).

### 23. ROC-AUC
The ROC curve plots recall (true-positive rate) against false-positive rate for every threshold; AUC = area under it =
probability that a random abnormal patient scores higher than a random normal one. 0.5 = random, 1 = perfect. With many
negatives it can look flattering.

### 24. PR-AUC
Area under the precision-recall curve (average precision). Focuses on the positive (abnormal) class, so it is more
informative when positives are rare. A random model scores ≈ the positive rate (0.25 here). Our Stage-1 primary metric.

### 25. Macro-F1
Compute F1 for each class separately, then take the plain average, so hyperthyroid (42 test patients) counts as much as
normal (1,142). Weighted-F1 instead weights by class size and is dominated by Normal.

### 26. MCC and balanced accuracy
MCC (Matthews correlation coefficient) uses all four confusion cells; 0 = chance, 1 = perfect; robust to imbalance.
Balanced accuracy = average recall over classes.

### 27. Calibration
A model is calibrated if, among patients given risk 30 %, about 30 % really are abnormal. Boosted trees rank well but
their probabilities can be off. **Isotonic regression** learns a monotone step function from raw score to observed
rate; **Platt/sigmoid** fits a logistic curve. We compared none / sigmoid / isotonic on out-of-fold predictions; isotonic
had the lowest calibration error (ECE 0.005 vs 0.008 raw and 0.012 sigmoid).

### 28. Threshold optimisation
The model gives a risk; the threshold turns it into a decision. Lower threshold → more recall, less precision. We pick
the threshold with the **highest recall among those with precision ≥ 0.85** on out-of-fold training predictions: 0.200
(not 0.5). At 0.5 the test recall would fall from 0.989 to 0.902 (37 instead of 4 missed patients, but 27 instead of 83 false alarms).

### 29. SHAP
SHapley Additive exPlanations: from game theory, each feature's fair share of moving the prediction away from the
average prediction. prediction = base value + Σ contributions. **TreeExplainer** is exact and fast for tree models; a
**permutation explainer** works for any model. Global importance = mean |SHAP| over patients.

### 30. Fairness
Checking that error rates do not differ unacceptably between groups (sex, age). We compare precision, recall, false-
positive rate, false-negative rate and selection rate (share flagged) per group with the overall value.

### 31. Two-stage classification
First decide *whether* something is wrong (screening, tuned for recall), then *what* it is (typing, trained only on
abnormal patients). Mirrors clinical practice. Risk: **error propagation**: a Stage-1 miss can never be corrected by Stage 2.

### 32. Why the best models were selected
Stage 1: XGBoost had the highest mean CV PR-AUC (0.982) and is the fastest of the three statistically tied leaders.
Stage 2: XGBoost had the highest mean CV macro-F1 (0.965). Both read blanks, so the final system never fills in a value.
Choices used CV on training data only; the test set was never used to select (even though Extra Trees would have scored
higher on the Stage-2 test, 0.953 vs 0.923).

### 33. Why the final architecture suits the problem
Screening needs (a) very high recall, (b) a controllable false-alarm rate, (c) an interpretable risk. The two-stage
design gives a calibrated risk with an explicit threshold (98.9 % of abnormal test patients caught), and a specialised
typing model (Stage-2 macro-F1 0.923 on true abnormal patients). Its overall macro-F1 ties with the flat model
(0.873 vs 0.873), and the flat model makes fewer false alarms; the trade-off is stated openly.

---

# Part B: The project in two minutes (execution flow)
1. **Data:** 9,172 Garvan Institute records → map letter codes to Normal/Hypo/Hyper/Other → remove 1,563 already-treated
   patients using medication/treatment flags → remove 12 contradictory and 9 duplicate records → 7,588 patients.
   Fix impossible ages (set to blank) and pregnant-with-missing-sex; drop TBG (96 % missing).
2. **Split** 80/20, stratified. The test set is locked away.
3. **Preprocessing experiments** with 5-fold CV on two preprocessing profiles. Missing values: **left blank** for the
   five models that read blanks, mean-filled only for the others. Plus missing indicators, clinical features,
   RobustScaler and mutual-information selection for scale-sensitive models, nothing else for trees; no resampling.
4. **Ten algorithms × three tasks** (Stage 1, Stage 2, flat), baselines then Optuna, re-scored on fresh folds.
5. **Selection:** Stage 1 XGBoost (PR-AUC 0.982), Stage 2 XGBoost (macro-F1 0.965), flat LightGBM (0.916).
6. **Calibration & threshold** on out-of-fold predictions: isotonic, threshold 0.200.
7. **Test:** two-stage macro-F1 0.873, recall 98.9 %, 4 missed of 376 (83 false alarms); flat 0.873, 31 missed
   (36 false alarms); TSH rule 0.433.
8. **SHAP:** T3, TSH, TT4, FTI drive screening; TSH and FTI separate the types: medically sensible.
9. **Fairness:** recall ≥ 0.979 in all groups; precision lower for women and young patients.
10. **App:** Streamlit, loads the saved pipelines (identical preprocessing), requires age and TSH, warns about
    unusual values, shows risk, type, SHAP (skipped tests marked "(not done)").

---

# Part C: 60 likely viva questions

**Data and labels**

1. **Why this dataset?** Real hospital referrals with history *and* lab tests *and* a detailed diagnosis code, so it
   supports both stages; widely cited; messy enough that preprocessing matters.
2. **How did you create the four classes?** From the UCI letter codes: A-D hyper, E-H hypo, I/J/K/R/S/T other, `-` normal.
   `X|Y` → Y (UCI: "more likely Y"); with several letters, the hypo/hyper finding wins because it drives treatment.
3. **Why remove treated patients?** Their labs reflect the medication (a hypothyroid patient on thyroxine looks normal),
   and they are already diagnosed; the tool is for screening undiagnosed patients.
4. **Why decide "treated" from flags and not from the label?** At prediction time we know medication history but not
   the diagnosis. Using the label to choose the data would leak the answer into the data selection.
5. **What were the 12 extra removed records?** Untreated by every flag but labelled with a treatment code (L, O):
   self-contradictory, and the label cannot be mapped to the 4 classes.
6. **How did you handle age 65,526?** Physically impossible → set to missing (a blank for the tree models, mean-filled
   for the others), so the patient's valid lab results are kept.
7. **Why set sex = F for pregnant patients with missing sex?** It is a logical deduction from the same record, not a guess.
8. **Why drop TBG?** 96 % missing; imputing it would invent data. (Limitation: it identifies some "Other" patients.)
9. **Why remove duplicates?** A copy in both training and test inflates the score, since the model is tested on what it saw.
10. **Class distribution?** Normal 75.2 %, Other 13.9 %, Hypothyroid 8.1 %, Hyperthyroid 2.8 %.

**Preprocessing**

11. **Why keep the `_measured` columns?** Missingness depends on the class (chi-square p ≈ 10⁻¹³ for TSH); doctors
    order tests when suspicious. They are exact missing-value indicators, which the mean-filled models need. With blanks
    left in place, the tree models already see "not measured", so for them the flags are now nearly redundant
    (0.973 without vs 0.972 with, within noise); they are kept because the brief requires the information.
12. **Why don't you fill in missing values?** An imputed lab value is a guess presented as a measurement. The five tree
    models read blanks directly, and for them leaving blanks scored best (0.972 vs mean 0.970, median 0.970, KNN 0.968,
    iterative 0.968). Only the models that cannot read blanks (LR, KNN, SVM, Gaussian NB, AdaBoost) and SMOTE get mean
    filling; for them mean was as good as the complex methods, so the simplest won.
13. **Why recompute FTI?** FTI is defined as TT4/T4U, so an exact value beats a statistical estimate.
14. **Why not delete outliers?** 92 % of TSH IQR outliers are abnormal patients; the extreme value *is* the disease.
15. **Why RobustScaler?** Median/IQR are not pulled by extreme TSH values; CV 0.804 vs 0.756 (Standard) vs 0.697 (MinMax).
16. **Why no scaling for trees?** Trees compare values with thresholds; any monotone rescaling gives the same splits
    (confirmed: 0.972 vs 0.972).
17. **Why no log / Yeo-Johnson transform?** No CV gain (scaled 0.756 vs 0.759 Yeo-Johnson: within noise), and
    `TSH_log_dev` already carries TSH on a log scale.
18. **Explain the decision rule.** Pick the simplest option whose mean score is within one fold-standard-deviation of
    the best: smaller differences are indistinguishable from noise.
19. **Why one factor at a time?** Each option is compared with the same starting point so the testing order does not
    matter; a combined check verifies the final mix.
20. **Did the combination help?** Yes for KNN (0.80 → 0.91). For the trees the final configuration equals the starting
    point (blanks, no scaling, no selection), so nothing changes. No for Logistic Regression in Stage 2
    (0.909 → 0.878), because choices were made on Stage 1. Reported as a limitation.
21. **Why does feature selection help KNN but not trees?** Irrelevant dimensions dilute distances; trees ignore weak
    features themselves and lose a little information when features are removed.
22. **Why is chi-square selection so bad?** Chi-square is meant for counts/frequencies; on min-max-scaled, heavy-tailed
    labs it ranks features poorly.

**Leakage and validation**

23. **How did you prevent leakage?** Split first; row-wise cleaning only; every learned step fitted inside each training
    fold; SMOTE inside folds; tuning, calibration and threshold on training/OOF data; test used once.
24. **Show a leak.** SMOTE before CV: PR-AUC 0.994 vs honest 0.973; precision 0.964 vs 0.897.
25. **What is an out-of-fold prediction?** The prediction for a patient made by the CV model that did not train on that patient.
26. **Why re-score tuned models on fresh folds?** The best Optuna trial was picked on the tuning folds, so its score is
    optimistic; new folds give a fairer comparison.
27. **Is your CV still optimistic?** Yes, somewhat (flat 0.916 CV vs 0.873 test) because hyper-parameters were chosen on
    the same training data. Nested CV would remove that; the untouched test set is the honest number.
28. **Why stratify?** To keep the 2.8 % hyperthyroid share in every fold and in the test set.

**Models and tuning**

29. **Why ten algorithms?** To compare families: linear, tree, bagging, randomised trees, distance, margin,
    probabilistic and three boosting methods, rather than assume one is best.
30. **Why is Logistic Regression so weak?** Abnormality is not linearly separable: "Other" patients sit inside normal
    lab ranges and hypo/hyper are at opposite extremes of TSH.
31. **Random Forest vs Extra Trees?** RF searches the best threshold among random features on bootstrap samples; ET picks
    random thresholds (lower variance, faster). ET 0.955 vs RF 0.981 here.
32. **Bagging vs boosting?** Bagging trains trees independently and averages (reduces variance); boosting trains them in
    sequence, each correcting the previous errors (reduces bias).
33. **XGBoost vs LightGBM?** Both gradient boosting; XGBoost grows level-wise with regularised leaf weights, LightGBM grows
    leaf-wise on histograms (faster). They tied here (0.982 vs 0.982). Both read blanks natively.
34. **What did Optuna tune for SVM / KNN / Decision Tree?** SVM: kernel (linear/RBF), C, gamma. KNN: K (1-75), uniform vs
    distance weighting, Euclidean/Manhattan/Chebyshev. DT: max_depth, min_samples_split, min_samples_leaf, ccp_alpha, criterion.
35. **How much did tuning help?** Most for AdaBoost (+0.085 Stage 1), Extra Trees (+0.047 Stage 1), Gaussian NB in
    Stage 2 (+0.131); little for LightGBM (+0.004). Preprocessing and algorithm choice mattered more.
36. **Why did tuning sometimes not help?** If no trial beat the defaults on the tuning folds we kept the defaults
    (in this run: the flat Decision Tree).
37. **Why XGBoost for Stage 1 if three models tie?** Highest mean, and the fastest of the three to train and predict
    (15 ms vs 30 ms for LightGBM and 375 ms for RF per 1,000 patients).
38. **Why XGBoost for Stage 2?** Highest mean CV macro-F1 (0.965). Extra Trees had a higher test score (0.953 vs 0.923)
    but switching on test results would be selecting on the test set.
39. **Why do SVM scores need special care?** SVC outputs decision distances, not probabilities; scikit-learn 1.9
    deprecated `probability=True`, so ranking metrics use `decision_function` and probabilities, when needed, come from
    separate calibration.

**Metrics, calibration and threshold**

40. **Why not accuracy?** "Always normal" scores 75 % accuracy and catches nobody (macro-F1 0.215).
41. **Why PR-AUC for Stage 1?** It focuses on the minority (abnormal) class and does not depend on a threshold.
42. **Why macro-F1 for Stage 2?** Each disorder counts equally, so rare hyperthyroidism is not drowned out.
43. **What does the reliability diagram show?** Predicted vs observed abnormal rates; isotonic lies closest to the diagonal.
44. **Why isotonic over sigmoid?** Lowest cross-fitted calibration error (0.005 vs 0.012); isotonic makes no shape
    assumption and we have enough data (6,070 patients).
45. **Explain the threshold rule medically.** A missed disorder can go untreated for years; a false alarm costs a repeat
    test. Maximise recall, but keep ≥ 85 % of alarms real so clinicians trust the tool.
46. **Why did test precision (0.818) fall below 0.85?** The threshold is estimated on training OOF predictions; the test
    sample differs. The floor is a target, not a guarantee; a deployment would monitor and re-set it.
47. **What would threshold 0.5 do?** Test recall 0.902, precision 0.926: 37 missed abnormal patients instead of 4, but
    27 false alarms instead of 83.

**Two-stage vs flat**

48. **Which architecture is better?** Tied on macro-F1 (0.873 vs 0.873). Two-stage misses 4 abnormal patients vs 31;
    flat makes 36 false alarms vs 83. For screening, two-stage; if false alarms are costly, flat.
49. **What is McNemar's test?** It compares two models on the *same* patients, looking only at patients where exactly one
    is right: 48 vs 25 in favour of flat, p ≈ 0.01, so the flat model gets more exact classes right.
50. **What is error propagation?** Stage-1 mistakes cannot be fixed by Stage 2: misses become "Normal", false alarms are
    forced into a disorder (mostly "Other", which is why Other precision is 0.713).
51. **Why evaluate Stage 2 separately?** To separate Stage 2's own skill (macro-F1 0.923 on true abnormal patients)
    from errors inherited from Stage 1 (end-to-end 0.873).

**Explainability, fairness, app**

52. **What does SHAP say?** Stage 1: T3, TSH, TT4, FTI, T4U dominate; low T3 also signals non-thyroidal illness. Stage 2:
    TSH separates hypothyroid/other; FTI, T3 and the T3/TT4 ratio identify hyperthyroidism. All are medically sensible.
53. **Which explainer for which model?** TreeExplainer (exact) for both stages, since both are XGBoost. The code falls
    back to a permutation explainer for models TreeExplainer does not support (e.g. AdaBoost, KNN, SVM).
54. **SHAP vs permutation importance?** SHAP explains individual predictions on the processed features; permutation
    importance measures the score drop on the original columns. They agree on the top features.
55. **Is the model fair?** Recall ≥ 0.979 in every group. Precision is lower for women (0.789 vs 0.871) and 20-39 year olds
    (0.738): more false alarms there. Small groups (under-20s: 17 abnormal) give uncertain estimates.
56. **Possible sources of bias?** 1980s single-centre population, different test-ordering habits by group, more women
    referred (thyroid disease is commoner in women), few young patients.
57. **How does the app guarantee identical preprocessing?** It loads the saved pipelines, which contain their fitted
    imputer/encoder/scaler/selector; `evaluate.py` confirms identical predictions through the app's input path.
58. **What happens with missing labs in the app?** Age and TSH are required: without TSH the system caught only 88 % of
    abnormal test patients at 48 % precision (vs 100 % and 87 % with it), and age is almost never missing in training.
    Any other test can be unticked: it stays blank (exactly as in training), `_measured` = 0, and the explanation labels it
    "(not done)". Values outside the 1st-99th training percentile and FTI values that don't match TT4 ÷ T4U trigger warnings.

**Limitations and future work**

59. **Main limitations?** Old, single-centre data; test-ordering signal may not transfer; heterogeneous "Other"; small
    hyperthyroid class; test precision (0.818) below the 0.85 target; CV optimism; preprocessing chosen on Stage 1; the app
    expects this dataset's units (nmol/L), not the ng/dL and µg/dL many labs report; not clinically validated.
60. **Future work?** External validation on a modern cohort (e.g. an Indian hospital); nested CV; stage-specific
    preprocessing; a cascade where Stage 2 may also answer "Normal" to cut false alarms; use TBG where available.
