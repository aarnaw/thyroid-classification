import altair as alt
import pandas as pd
import streamlit as st

from common import PRETTY, csv, fig, fmt_table, jsonf, page

page("Model Comparison", "📊")
st.title("Model comparison: all ten algorithms")
st.write("Cross-validation (CV) scores come from a **fresh 5-fold split of the training set** after tuning. "
         "Models were **selected on CV only**; held-out test scores are shown for transparency and were never used "
         "to choose anything.")

TASKS = {"Stage 1: Normal vs Abnormal": ("stage1", "pr_auc"),
         "Stage 2: Hypo vs Hyper vs Other": ("stage2", "macro_f1"),
         "Flat 4-class classifier": ("flat", "macro_f1")}
METRICS = {"stage1": ["pr_auc", "roc_auc", "accuracy", "precision", "recall", "f1", "macro_f1", "weighted_f1",
                      "balanced_accuracy", "mcc"],
           "stage2": ["macro_f1", "accuracy", "macro_precision", "macro_recall", "weighted_f1", "roc_auc_ovr",
                      "pr_auc_ovr", "balanced_accuracy", "mcc"]}
METRICS["flat"] = METRICS["stage2"]

tabs = st.tabs(list(TASKS) + ["Final systems (test set)", "Stage 1 vs Stage 2"])
for tab, (label, (task, primary)) in zip(tabs, TASKS.items()):
    with tab:
        df = csv(f"{task}_results.csv", index_col=0)
        sel = jsonf(f"{task}_selection.json")
        if df is None:
            st.info("Run train.py first.")
            continue
        st.markdown(f"**Selected: {PRETTY[sel['best']]}**: highest mean CV {primary} "
                    f"({sel['cv_mean']:.4f} ± {sel['cv_std']:.4f}). Within one standard deviation of it: "
                    + ", ".join(PRETTY[k] for k in sel["within_one_std_of_best"]) + ".")
        metric = st.selectbox("Rank by", METRICS[task], key=f"m_{task}")
        d = df.reset_index().assign(name=lambda x: x.model.map(PRETTY))
        chart = alt.Chart(d).mark_bar(cornerRadiusEnd=4, height=18).encode(
            x=alt.X(f"{metric}:Q", scale=alt.Scale(zero=False), title=f"CV {metric}"),
            y=alt.Y("name:N", sort="-x", title=None),
            color=alt.condition(alt.datum.selected, alt.value("#2a78d6"), alt.value("#b7d3f6")),
            tooltip=["name", alt.Tooltip(f"{metric}:Q", format=".4f"), alt.Tooltip("fit_seconds:Q", format=".3f"),
                     "tuning"]).properties(height=320)
        st.altair_chart(chart, width="stretch")
        show = [primary, f"{primary}_std"] + [m for m in METRICS[task] if m != primary] + [
            "fit_seconds", "predict_ms_per_1k", f"test_{primary}", "tuning"]
        rank = df[[c for c in show if c in df.columns]].copy()
        rank.insert(0, "rank", range(1, len(rank) + 1))
        rank.index = rank.index.map(PRETTY)
        st.dataframe(fmt_table(rank, 4), width="stretch")
        st.caption("fit_seconds = mean training time per CV fold; predict_ms_per_1k = prediction time in ms per 1,000 "
                   "patients. Test columns: fitted on the full training set, scored once on the held-out test set.")
        c1, c2 = st.columns(2)
        with c1:
            fig("model_comparison", f"{task}_baseline_vs_tuned")
            fig("model_comparison", f"{task}_cv_folds")
        with c2:
            fig("model_comparison", f"{task}_optuna_history")
            if task == "stage1":
                fig("model_comparison", "stage1_roc_pr_oof")
        fig("confusion_matrices", f"{task}_oof_all_models")
        tun = csv(f"{task}_tuning_summary.csv")
        with st.expander("Optuna tuning summary and best parameters"):
            st.dataframe(tun, hide_index=True, width="stretch")

with tabs[3]:
    final = csv("final_comparison.csv", index_col=0)
    st.dataframe(fmt_table(final, 4), width="stretch")
    mc = csv("mcnemar_tests.csv")
    st.markdown("**McNemar tests** (do two systems differ by more than chance on the same test patients?)")
    st.dataframe(mc, hide_index=True, width="stretch")
    s1t = csv("stage1_test_threshold.csv", index_col=0)
    st.markdown("**Stage 1 alone on the test set**: selected threshold vs default 0.5")
    st.dataframe(fmt_table(s1t, 4), width="stretch")
    s2i = csv("stage2_test_independent.csv")
    st.markdown("**Stage 2 alone on the TRUE abnormal test patients** (independent of Stage-1 errors)")
    st.dataframe(fmt_table(s2i, 4), hide_index=True, width="stretch")
    c1, c2 = st.columns(2)
    with c1:
        fig("confusion_matrices", "test_two_stage")
        fig("confusion_matrices", "test_stage1")
    with c2:
        fig("confusion_matrices", "test_flat")
        fig("confusion_matrices", "test_stage2_alone")
    fig("model_comparison", "final_test_comparison")
    fig("model_comparison", "final_roc_pr_test")
    fig("model_comparison", "learning_curves")
    with st.expander("Classification reports"):
        from common import RESULTS
        st.code(open(RESULTS / "classification_reports.txt").read())

with tabs[4]:
    a = csv("stage1_results.csv", index_col=0)
    b = csv("stage2_results.csv", index_col=0)
    both = pd.DataFrame({"Stage 1 PR-AUC": a["pr_auc"], "Stage 1 rank": a["pr_auc"].rank(ascending=False).astype(int),
                         "Stage 2 macro-F1": b["macro_f1"],
                         "Stage 2 rank": b["macro_f1"].rank(ascending=False).astype(int),
                         "Stage 1 fit s": a["fit_seconds"], "Stage 2 fit s": b["fit_seconds"]})
    both.index = both.index.map(PRETTY)
    st.dataframe(fmt_table(both.sort_values("Stage 1 rank"), 4), width="stretch")
    st.caption("The best algorithm is chosen independently for each stage; one model does not have to win both.")
