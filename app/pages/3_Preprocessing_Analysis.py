import json

import streamlit as st

from common import RESULTS, csv, fig, fmt_table, page

page("Preprocessing Analysis", "🧹")
st.title("Preprocessing analysis")
st.write("Every preprocessing technique was **compared with cross-validation on the training set** instead of being "
         "applied blindly. Each option is compared against the same simple starting point (one factor at a time), on "
         "two representative algorithms per profile: **scaled profile** (Logistic Regression, KNN → also used by "
         "SVM and Gaussian NB) and **tree profile** (LightGBM, Random Forest → all tree ensembles). Decision rule: "
         "the simplest option within one fold-standard-deviation of the best.")

dec = csv("preprocessing_decisions.csv")
st.subheader("Decisions")
st.dataframe(dec, hide_index=True, width="stretch")
cfg = json.load(open(RESULTS / "final_preprocessing_config.json"))
with st.expander("Final saved preprocessing configuration (final_preprocessing_config.json)"):
    st.json(cfg)

res = csv("preprocessing_results.csv")
FACT = {"Imputation": "imputation", "Missing-test indicators": "missing_indicators", "FTI recompute": "fti_recompute",
        "Feature engineering": "feature_engineering", "Scaling (scaled profile)": "scaling",
        "Scaling (tree profile)": "scaling_trees", "Outlier handling": "outliers", "Transformations": "transform",
        "Feature selection": "feature_selection", "Class imbalance": "imbalance"}
tabs = st.tabs(list(FACT))
for tab, (label, key) in zip(tabs, FACT.items()):
    with tab:
        fig("preprocessing", f"exp_{key}")
        d = res[res.factor == key]
        cols = ["task", "profile", "option", "model", "pr_auc", "pr_auc_std", "macro_f1", "recall", "precision",
                "fit_seconds"]
        st.dataframe(fmt_table(d[[c for c in cols if c in d.columns]], 4), hide_index=True, width="stretch")
        if key == "outliers":
            st.markdown("**Who are the IQR 'outliers'?** (training set)")
            st.dataframe(csv("iqr_outliers.csv"), hide_index=True, width="stretch")
            st.caption("Extreme lab values are mostly abnormal patients: an extreme TSH *is* the disease. Values are "
                       "therefore never deleted; capping was tested as an option.")
        if key == "missing_indicators":
            st.markdown("**Is missingness related to the diagnosis?** Chi-square test (training set)")
            st.dataframe(csv("missingness_chi2.csv"), hide_index=True, width="stretch")
            fig("eda", "02_missing_by_class")

st.subheader("Combined check: final configuration vs starting point")
cc = res[res.factor == "combined_check"]
st.dataframe(fmt_table(cc[["task", "profile", "option", "model", "pr_auc", "macro_f1"]], 4), hide_index=True,
             width="stretch")

st.subheader("Data leakage demonstration")
st.dataframe(fmt_table(csv("leakage_demo.csv"), 4), hide_index=True, width="stretch")
st.caption("Applying SMOTE before splitting puts synthetic near-copies of validation patients into training, which "
           "inflates every score. This project only resamples inside each training fold.")

st.subheader("Exploratory figures (training set)")
c1, c2 = st.columns(2)
with c1:
    fig("eda", "01_class_distribution")
    fig("eda", "04_correlation")
with c2:
    fig("eda", "03_labs_by_class")
    st.dataframe(csv("skewness.csv", index_col=0), width="stretch")
