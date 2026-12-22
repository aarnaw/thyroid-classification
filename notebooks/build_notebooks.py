"""
Builds the four project notebooks from the src/ modules and the saved results, then executes them
so every output shown is real.   python notebooks/build_notebooks.py
The notebooks import the same code as train.py, so they never drift from the actual pipeline.
"""
from pathlib import Path

import nbformat as nbf
from nbclient import NotebookClient

HERE = Path(__file__).resolve().parent
SETUP = """import sys, warnings, json
from pathlib import Path
ROOT = Path.cwd().parent if Path.cwd().name == "notebooks" else Path.cwd()
sys.path.insert(0, str(ROOT))
warnings.filterwarnings("ignore")
import numpy as np, pandas as pd
from IPython.display import Image, display, Markdown
import config
pd.set_option("display.width", 200); pd.set_option("display.max_columns", 40)
R, FIG = config.RESULTS_DIR, config.FIGURES_DIR
def show(folder, name, width=900): display(Image(filename=str(FIG / folder / f"{name}.png"), width=width))"""


def md(s):
    return nbf.v4.new_markdown_cell(s.strip())


def code(s):
    return nbf.v4.new_code_cell(s.strip())


NOTEBOOKS = {
    "01_dataset_analysis.ipynb": [
        md("""# 01 · Dataset analysis and cleaning
**Goal:** understand every column of the UCI `thyroid0387` file, map the diagnosis codes to four functional
classes, and clean the data with fixed, row-wise rules (no statistics learned, so no leakage)."""),
        code(SETUP),
        md("## 1. Raw data\nThe loader refuses the file unless it has the 31 expected columns and 9,172 records."),
        code("""from src.data_loader import load_raw
raw = load_raw()
print(raw.shape)
raw.head()"""),
        md("## 2. Data dictionary\nType (numerical / categorical / boolean), role, meaning and missingness of each column."),
        code("""from src.data_cleaning import data_dictionary
data_dictionary(raw)"""),
        md("""## 3. Diagnosis codes → four classes
`-` = Normal; A-D = Hyperthyroid; E-H = Hypothyroid; I, J, K, R, S, T = Other; L-Q describe treatment status.
`X|Y` means "consistent with X, but more likely Y" (UCI documentation), so Y is used. With several letters, the
thyroid-function finding (hypo/hyper) wins."""),
        code("""from src.data_cleaning import diagnosis_to_class
pd.read_csv(R / "diagnosis_code_mapping.csv").head(20)"""),
        md("""## 4. Cleaning
Treated patients are removed using the **treatment flags**, not the label: at prediction time we know a patient's
medication history but not their diagnosis."""),
        code("""from src.data_cleaning import clean_dataset
clean, log = clean_dataset(raw)
log.to_frame()[["step", "rows_before", "rows_after", "rows_removed", "detail"]]"""),
        code("""clean["target_class"].value_counts().to_frame("patients").assign(share=lambda d: (d.patients / d.patients.sum()).round(3))"""),
        code("""show("eda", "01_class_distribution")"""),
        md("## 5. Missing values\nPercent missing per class. T3 is far more often missing for Normal patients: doctors order it when they suspect a problem."),
        code("""pd.read_csv(R / "missing_value_report.csv", index_col=0)"""),
        code("""show("eda", "02_missing_by_class", 700)
pd.read_csv(R / "missingness_chi2.csv")"""),
        md("A chi-square test confirms that missingness depends on the class, so the `_measured` indicators are kept as features."),
        md("## 6. Lab values, skewness, outliers and correlation (training set only)"),
        code("""show("eda", "03_labs_by_class")
pd.read_csv(R / "skewness.csv", index_col=0)"""),
        code("""pd.read_csv(R / "iqr_outliers.csv")"""),
        md("Most IQR 'outliers' are abnormal patients: an extreme TSH is the disease itself, so outliers are not deleted."),
        code("""show("eda", "04_correlation", 500)"""),
        code("""pd.read_csv(R / "split_summary.csv", index_col=0)"""),
    ],
    "02_preprocessing_experiments.ipynb": [
        md("""# 02 · Preprocessing experiments
Each technique is compared with 5-fold cross-validation on the training set (preprocessing re-fitted inside every
fold). Representatives: Logistic Regression and KNN for the **scaled profile**, LightGBM and Random Forest for the
**tree profile**. Rule: the simplest option within one fold standard deviation of the best."""),
        code(SETUP),
        code("""dec = pd.read_csv(R / "preprocessing_decisions.csv"); dec"""),
        code("""print(json.dumps(json.load(open(R / "final_preprocessing_config.json")), indent=1))"""),
        md("## The pipeline, step by step\nBuilt from the final Stage-1 tree-profile configuration and fitted on the training set only."),
        code("""import train
from src.preprocessing import make_preprocessor
from src.preprocessing_experiments import load_profiles
X_tr, X_te, y_tr, y_te, *_ = train.get_split()
cfg = load_profiles()["stage1"]["tree"]
pre = make_preprocessor(cfg)
Xt = pre.fit_transform(X_tr, (y_tr > 0).astype(int))
print(pre)
print(Xt.shape); Xt.head()"""),
        md("### Engineered features (formula → value) for three training patients"),
        code("""Xt[["TSH", "T3", "TT4", "T4U", "FTI", "T3_TT4_ratio", "TSH_category", "TSH_log_dev", "age_group",
    "n_tests_ordered", "n_queries", "n_risk_flags"]].head(3)"""),
        md("""## Missing values: blanks stay blank where the model can read them
**Project rule: never invent a patient's lab values when the model can work without them.**

* **Decision Tree, Random Forest, Extra Trees, XGBoost, LightGBM** read blanks directly. During training each split
  learns which branch a patient with a missing value should follow, learned from the real patients who also skipped
  that test. For these models nothing is filled in (`imputer = "none"`).
* **Logistic Regression, KNN, SVM, Gaussian NB, AdaBoost** and **SMOTE** cannot read blanks, so for them (and only them)
  blanks are filled with the training mean.
* Engineered features built from a blank value stay blank (no TSH → no `TSH_category`).

The imputation experiment below still compares all options. For the tree profile, leaving blanks scored **best** of the
five options, so the rule and the evidence agree."""),
        code("""res = pd.read_csv(R / "preprocessing_results.csv")
imp = res[(res.factor == "imputation")].pivot_table(index=["profile", "option"], columns="model", values="pr_auc")
imp.assign(mean=imp.mean(axis=1)).round(4)"""),
        code("""print("Blanks kept in the final Stage-1 input:", int(Xt[["TSH", "T3", "TT4", "T4U", "FTI"]].isna().sum().sum()),
      "| T3 blanks:", int(Xt["T3"].isna().sum()), "of", len(Xt), "training patients")"""),
        md("## Experiment results by factor"),
        code("""res = pd.read_csv(R / "preprocessing_results.csv")
for f in ["imputation", "missing_indicators", "fti_recompute", "feature_engineering", "scaling", "scaling_trees",
          "outliers", "transform", "feature_selection"]:
    display(Markdown(f"### {f}"))
    show("preprocessing", f"exp_{f}", 850)"""),
        md("## Feature selection: what does the consensus vote pick? (fitted on Stage-1 training data)"),
        code("""from src.preprocessing import FeatureSelector
sel = FeatureSelector("consensus", k=15, min_votes=3).fit(Xt, (y_tr > 0).astype(int))
sel.votes_"""),
        md("## Class imbalance (decided separately for Stage 1, Stage 2 and the flat model)"),
        code("""show("preprocessing", "exp_imbalance", 1000)
res[res.factor == "imbalance"].pivot_table(index=["task", "option"], columns="model", values=["pr_auc", "macro_f1"]).round(4)"""),
        md("## Combined check and leakage demonstration"),
        code("""res[res.factor == "combined_check"][["task", "profile", "option", "model", "pr_auc", "macro_f1"]].round(4)"""),
        code("""pd.read_csv(R / "leakage_demo.csv").round(4)"""),
    ],
    "03_model_training.ipynb": [
        md("""# 03 · Training the ten algorithms
Shows how one leakage-free CV evaluation works, then the full results that `train.py` produced for Stage 1,
Stage 2 and the flat classifier (baseline → Optuna tuning → re-scoring on fresh folds)."""),
        code(SETUP),
        code("""import train
from src.model_definitions import SPECS
from src.model_training import cv_evaluate, make_folds
from src.preprocessing_experiments import load_profiles
X_tr, X_te, y_tr, y_te, *_ = train.get_split()
profiles = load_profiles()
pd.DataFrame([{"algorithm": s.name, "family": s.family, "profile": "scaled" if s.needs_scaling else "tree",
               "balance method": s.balance_method(), "baseline params": s.baseline} for s in SPECS.values()])"""),
        md("## One CV run, live: Gaussian Naive Bayes on Stage 1\nEvery fold re-fits the preprocessing on the training part only."),
        code("""X1, y1 = train.task_data("stage1", X_tr, y_tr)
r = cv_evaluate("gaussian_nb", X1, y1, "stage1", profiles["stage1"]["scaled"])
r["folds"].round(4)"""),
        md("## Stage 1 · Normal vs Abnormal (primary metric PR-AUC)"),
        code("""pd.read_csv(R / "stage1_tuning_summary.csv")"""),
        code("""pd.read_csv(R / "stage1_results.csv", index_col=0)[["algorithm", "pr_auc", "pr_auc_std", "roc_auc", "recall",
    "precision", "f1", "balanced_accuracy", "mcc", "fit_seconds", "tuning"]].round(4)"""),
        code("""show("model_comparison", "stage1_pr_auc_bars", 700); show("model_comparison", "stage1_optuna_history", 700)"""),
        md("## Stage 2 · Hypothyroid vs Hyperthyroid vs Other (abnormal training patients only; macro-F1)"),
        code("""pd.read_csv(R / "stage2_tuning_summary.csv")"""),
        code("""pd.read_csv(R / "stage2_results.csv", index_col=0)[["algorithm", "macro_f1", "macro_f1_std", "accuracy",
    "macro_precision", "macro_recall", "weighted_f1", "balanced_accuracy", "mcc", "fit_seconds", "tuning"]].round(4)"""),
        code("""show("model_comparison", "stage2_macro_f1_bars", 700)"""),
        md("## Flat 4-class classifier"),
        code("""pd.read_csv(R / "flat_results.csv", index_col=0)[["algorithm", "macro_f1", "macro_f1_std", "weighted_f1",
    "balanced_accuracy", "mcc", "fit_seconds", "tuning"]].round(4)"""),
        md("## Best parameters"),
        code("""print(json.dumps(json.load(open(R / "best_parameters.json")), indent=1, default=str)[:4000])"""),
        md("## Calibration and threshold (Stage 1, out-of-fold training predictions)"),
        code("""display(pd.read_csv(R / "calibration_comparison.csv", index_col=0).round(4))
print(json.load(open(R / "final_model_meta.json"))["threshold"])
show("calibration", "calibration_threshold")"""),
    ],
    "04_model_comparison.ipynb": [
        md("""# 04 · Model comparison and final evaluation
The held-out test set (20 %, never used for any choice) evaluates Stage 1 alone, Stage 2 alone on the true abnormal
patients, the complete two-stage system, the flat classifier and two baselines."""),
        code(SETUP),
        code("""final = pd.read_csv(R / "final_comparison.csv", index_col=0); final.round(4)"""),
        code("""pd.read_csv(R / "mcnemar_tests.csv")"""),
        code("""pd.read_csv(R / "stage1_test_threshold.csv", index_col=0).round(4)"""),
        code("""pd.read_csv(R / "stage2_test_independent.csv").round(4)"""),
        code("""print(open(R / "classification_reports.txt").read())"""),
        code("""show("confusion_matrices", "test_two_stage", 500); show("confusion_matrices", "test_flat", 500)"""),
        code("""show("model_comparison", "final_test_comparison"); show("model_comparison", "final_roc_pr_test")"""),
        md("## Out-of-fold comparison of all ten algorithms"),
        code("""show("model_comparison", "stage1_roc_pr_oof"); show("confusion_matrices", "stage1_oof_all_models")"""),
        code("""show("model_comparison", "stage1_cv_folds", 700); show("model_comparison", "learning_curves")"""),
        md("## Explainability (SHAP) and fairness"),
        code("""show("explainability", "shap_stage1_summary", 700); show("explainability", "shap_stage2_per_class", 700)"""),
        code("""pd.read_csv(R / "shap_stage1_importance.csv", index_col=0).head(12).round(4)"""),
        code("""show("fairness", "fairness_by_group")
pd.read_csv(R / "fairness_results.csv")[["attribute", "group", "patients", "abnormal", "precision", "recall",
    "false_positive_rate", "false_negative_rate", "selection_rate", "recall_diff_vs_overall"]].round(3)"""),
        md("## Reproducibility check: reload the saved final model in this fresh kernel"),
        code("""import joblib, train
from src import model_evaluation as ev
b = joblib.load(config.FINAL_MODEL_FILE)
_, X_te, _, y_te, *_ = train.get_split()
p = b["model"].predict(X_te)
print("macro-F1 from the reloaded model:", round(ev.multiclass_metrics(y_te.values, p, n_classes=4)["macro_f1"], 4))"""),
    ],
}

if __name__ == "__main__":
    for name, cells in NOTEBOOKS.items():
        nb = nbf.v4.new_notebook()
        nb.cells = cells
        nb.metadata["kernelspec"] = {"name": "python3", "display_name": "Python 3", "language": "python"}
        NotebookClient(nb, timeout=900, kernel_name="python3", resources={"metadata": {"path": str(HERE)}}).execute()
        nbf.write(nb, HERE / name)
        print("executed", name)
