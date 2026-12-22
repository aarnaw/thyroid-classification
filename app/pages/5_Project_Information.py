import streamlit as st

from common import DISCLAIMER, PRETTY, SPECS, csv, fig, fmt_table, jsonf, page

page("Project Information", "📘")
st.title("Project information")
meta = jsonf("final_model_meta.json")

tabs = st.tabs(["Dataset", "Methodology", "Algorithms", "Fairness", "Limitations & disclaimer"])
with tabs[0]:
    st.markdown("""
**UCI Thyroid Disease, `thyroid0387`**: 9,172 referral records from the Garvan Institute, Sydney (1984-1987):
age, sex, 10 medical-history flags, 4 treatment flags, 6 blood tests (TSH, T3, TT4, T4U, FTI, TBG) with
'measured' flags, referral source and a letter-coded diagnosis.
""")
    st.dataframe(csv("data_dictionary.csv"), hide_index=True, width="stretch")
    st.subheader("Cleaning steps")
    st.dataframe(csv("cleaning_summary.csv"), hide_index=True, width="stretch")
    st.subheader("Diagnosis code → class")
    st.dataframe(csv("diagnosis_code_mapping.csv"), hide_index=True, width="stretch")
    st.subheader("Missing values by class (%)")
    st.dataframe(csv("missing_value_report.csv", index_col=0), width="stretch")
    fig("eda", "01_class_distribution")
with tabs[1]:
    st.markdown(f"""
1. **Scope:** untreated patients only, decided from treatment history (not from the label).
2. **Split:** stratified 80/20 train/test (seed 42). The test set is used once, at the end.
3. **No invented lab values:** the five tree models that can read blanks (Decision Tree, Random Forest, Extra Trees,
   XGBoost, LightGBM) get missing tests left blank; only the models that cannot (Logistic Regression, KNN, SVM,
   Gaussian NB, AdaBoost) and SMOTE use mean filling. The app requires age and TSH.
4. **Leakage-free preprocessing:** every learned step (imputer, encoder, outlier fences, transforms, scaler,
   feature selection, SMOTE) is fitted inside each cross-validation training fold.
5. **Preprocessing experiments:** each technique compared with 5-fold CV; simplest option within noise chosen.
6. **Ten algorithms** trained and compared for Stage 1, Stage 2 and a flat 4-class model.
7. **Optuna tuning:** every algorithm explored; the three most promising per task get extra trials
   (Stage 1 objective PR-AUC, Stage 2 and flat macro-F1). Tuned models re-scored on fresh folds.
8. **Selection:** best mean CV score per stage, chosen independently.
9. **Calibration & threshold:** Stage-1 {meta['calibration']} calibration; threshold {meta['threshold']['threshold']:.3f}
   = maximum out-of-fold recall subject to precision ≥ {meta['precision_target']:.0%}.
10. **Evaluation:** held-out test set: Stage 1 alone, Stage 2 alone on true abnormal patients, the full two-stage
   system, the flat model and two baselines (always-Normal, TSH rule); bootstrap CIs and McNemar tests.
11. **SHAP** explanations, permutation importance and **fairness** by age and sex.
""")
with tabs[2]:
    for k, s in SPECS.items():
        st.markdown(f"**{s.name}** ({s.family}). {s.how_it_works}")
    st.json(jsonf("best_parameters.json"), expanded=False)
with tabs[3]:
    fig("fairness", "fairness_by_group")
    st.dataframe(fmt_table(csv("fairness_results.csv"), 3), hide_index=True, width="stretch")
    st.caption("Stage-1 screening decision of the final two-stage system on the held-out test set. Small groups "
               "(few abnormal patients) have wide confidence intervals; differences there may be chance.")
with tabs[4]:
    st.markdown("""
- **Historical, single-centre data** (1984-87, one Australian laboratory). Assays, reference ranges and test-ordering
  habits have changed; performance on a modern hospital population is unknown.
- **Test-ordering signal:** the `_measured` flags capture *which tests the doctor ordered*. They help here, but this
  habit may not transfer to other hospitals (dataset shift).
- **'Other' is heterogeneous** (non-thyroidal illness, binding-protein changes, discordant results) and is the main
  source of errors; TBG, which identifies some of these, is 96 % missing and was dropped.
- **Small minority groups:** only a few hundred hyperthyroid patients; young and 'unknown-sex' groups are small, so
  their fairness estimates are uncertain.
- **Treated patients excluded**, so the system does not apply to anyone already on thyroid treatment.
- **Not clinically validated.**
""")
    st.error(DISCLAIMER)
