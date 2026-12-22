"""
config.py - every setting of the project lives here, in one place.

Change a value here and every script (train.py, evaluate.py, the app) uses it.
Run a quick smoke test of the whole pipeline with:   FAST=1 python train.py
"""
import os
from pathlib import Path

# ----------------------------------------------------------------------------- paths
ROOT = Path(__file__).resolve().parent
RAW_DATA = ROOT / "data" / "raw" / "thyroidDF.csv"
PROCESSED_DIR = ROOT / "data" / "processed"
CLEAN_DATA = PROCESSED_DIR / "thyroid_clean.csv"
SPLIT_FILE = PROCESSED_DIR / "train_test_split.csv"
MODELS_DIR = ROOT / "models"
RESULTS_DIR = ROOT / "results"
FIGURES_DIR = ROOT / "figures"
FINAL_MODEL_FILE = MODELS_DIR / "final_pipeline" / "two_stage_model.joblib"

# ----------------------------------------------------------------------------- run settings
FAST = os.environ.get("FAST") == "1"          # smoke-test mode: fewer folds/trials, same code path
SEED = 42                                     # one seed controls every random step (reproducibility)
TEST_SIZE = 0.20                              # 80 % train / 20 % untouched test
N_FOLDS = 3 if FAST else 5                    # stratified K-fold cross-validation
EXPLORE_TRIALS = 2 if FAST else 12            # Optuna trials given to EVERY algorithm (hyper-parameter study)
EXTRA_TRIALS = 2 if FAST else 28              # additional trials for the top candidates (total 40)
TOP_K_TUNE = 3                                # how many "most promising" algorithms get the extra trials
PRECISION_TARGET = 0.85                       # Stage-1 threshold rule: max recall s.t. precision >= 85 %
N_JOBS = 2                                    # CPU cores used by models that support parallelism
N_BOOTSTRAP = 200 if FAST else 1000           # bootstrap resamples for test-set confidence intervals

# ----------------------------------------------------------------------------- classes
CLASS_NAMES = ["Normal", "Hypothyroid", "Hyperthyroid", "Other"]   # 4-class ids 0..3
STAGE1_NAMES = ["Normal", "Abnormal"]                              # stage-1 ids 0..1
STAGE2_NAMES = ["Hypothyroid", "Hyperthyroid", "Other"]            # stage-2 ids 0..2

# ----------------------------------------------------------------------------- columns
LAB_COLS = ["TSH", "T3", "TT4", "T4U", "FTI"]
MEASURED_COLS = [f"{c}_measured" for c in LAB_COLS]               # "was the test ordered?" flags
TREATMENT_COLS = ["on_thyroxine", "on_antithyroid_meds", "I131_treatment", "thyroid_surgery"]
HISTORY_COLS = ["query_on_thyroxine", "sick", "pregnant", "query_hypothyroid", "query_hyperthyroid",
                "lithium", "goitre", "tumor", "hypopituitary", "psych"]
NUMERIC_COLS = ["age"] + LAB_COLS
CATEGORICAL_COLS = ["sex", "referral_source"]
BOOLEAN_COLS = HISTORY_COLS + MEASURED_COLS
FEATURE_COLS = NUMERIC_COLS + CATEGORICAL_COLS + BOOLEAN_COLS      # model input (before preprocessing)
REFERRAL_SOURCES = ["other", "SVI", "SVHC", "STMW", "SVHD", "WEST"]

# ----------------------------------------------------------------------------- missing values
# Project rule: never invent a patient's lab values when the model can work without them.
# These five algorithms read blanks (NaN) directly: during training each tree split learns which branch a
# patient with a missing value should follow, learned from the real patients who also skipped that test.
READS_BLANKS = {"decision_tree", "random_forest", "extra_trees", "xgboost", "lightgbm"}
# The other five (Logistic Regression, KNN, SVM, Gaussian NB, AdaBoost) and SMOTE cannot read blanks;
# for them, and only for them, blanks are filled with the training mean.
FALLBACK_IMPUTER = "mean"

# Adult TSH reference interval (mIU/L) - used only by row-wise engineered features and the clinical baseline.
TSH_LOW, TSH_HIGH = 0.4, 4.0
AGE_BINS = [20, 40, 60]                                            # -> groups <20, 20-39, 40-59, 60+
AGE_GROUP_NAMES = ["<20", "20-39", "40-59", "60+"]
MAX_PLAUSIBLE_AGE = 100

# ----------------------------------------------------------------------------- UCI diagnosis codes
# From thyroid0387.names (Garvan Institute). Letters are grouped by the thyroid's FUNCTIONAL state.
UCI_CODES = {
    "A": ("hyperthyroid", "Hyperthyroid"), "B": ("T3 toxic", "Hyperthyroid"),
    "C": ("toxic goitre", "Hyperthyroid"), "D": ("secondary toxic", "Hyperthyroid"),
    "E": ("hypothyroid", "Hypothyroid"), "F": ("primary hypothyroid", "Hypothyroid"),
    "G": ("compensated hypothyroid", "Hypothyroid"), "H": ("secondary hypothyroid", "Hypothyroid"),
    "I": ("increased binding protein", "Other"), "J": ("decreased binding protein", "Other"),
    "K": ("concurrent non-thyroidal illness", "Other"),
    "L": ("consistent with replacement therapy", "Treatment"), "M": ("underreplaced", "Treatment"),
    "N": ("overreplaced", "Treatment"), "O": ("antithyroid drugs", "Treatment"),
    "P": ("I131 treatment", "Treatment"), "Q": ("surgery", "Treatment"),
    "R": ("discordant assay results", "Other"), "S": ("elevated TBG", "Other"),
    "T": ("elevated thyroid hormones", "Other"),
}

# ----------------------------------------------------------------------------- the 10 algorithms
ALGORITHMS = ["logistic_regression", "decision_tree", "random_forest", "extra_trees", "knn",
              "svm", "gaussian_nb", "adaboost", "xgboost", "lightgbm"]

# ----------------------------------------------------------------------------- metrics
STAGE1_PRIMARY = "pr_auc"       # Stage 1 (Normal vs Abnormal) is ranked by PR-AUC
STAGE2_PRIMARY = "macro_f1"     # Stage 2 (type of abnormality) and the flat model by macro-F1
FLAT_PRIMARY = "macro_f1"
