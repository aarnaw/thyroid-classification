import numpy as np
import pandas as pd
import streamlit as st

from common import PRETTY, config, csv, fig, load_bundle, page, test_data, train_background

page("Model Explainability", "🔍")
from src.explainability import PipelineExplainer, top_contributions  # noqa: E402

bundle = load_bundle()
model = bundle["model"]
st.title("Model explainability (SHAP)")
st.write("SHAP splits each prediction into additive contributions per feature: "
         "**prediction = base value + sum of feature contributions**. Positive values push the Stage-1 model "
         "towards *Abnormal*. The explainer always belongs to the model that makes the prediction.")

t1, t2, t3 = st.tabs(["Stage 1 global", "Stage 2 global", "Explain one test patient"])
with t1:
    c1, c2 = st.columns([1.2, 1])
    with c1:
        fig("explainability", "shap_stage1_summary",
            "Each dot is a test patient; colour = feature value (red high, blue low); x = SHAP contribution.")
    with c2:
        fig("explainability", "shap_stage1_bar")
    st.subheader("Example explanations (one correctly classified test patient per class)")
    cols = st.columns(2)
    for i, name in enumerate(config.CLASS_NAMES):
        with cols[i % 2]:
            fig("explainability", f"shap_waterfall_{name.lower()}")
    fig("explainability", "permutation_importance",
        "Model-agnostic check on the ORIGINAL input columns: how much the test score drops when a column is shuffled.")
with t2:
    fig("explainability", "shap_stage2_per_class")
    st.dataframe(csv("shap_stage2_importance.csv", index_col=0).sort_values("Hypothyroid", ascending=False)
                 .style.format("{:.3f}"), width="stretch")

with t3:
    Xte, yte, te = test_data()
    cls = st.selectbox("True class of the test patient", config.CLASS_NAMES)
    idx = np.where(yte.values == config.CLASS_NAMES.index(cls))[0]
    i = st.slider("Which patient (index within that class)", 0, len(idx) - 1, 0)
    row = Xte.iloc[[idx[i]]]
    det = model.predict_details(row).iloc[0]
    a, b, c = st.columns(3)
    a.metric("True diagnosis", f"{cls} ({te.loc[idx[i], 'target_code']})")
    b.metric("Predicted", det.prediction)
    c.metric("Stage-1 risk", f"{det.risk:.1%}")
    st.dataframe(row.T.rename(columns={row.index[0]: "input value"}).astype(str), width="stretch", height=240)

    @st.cache_resource
    def stage1_explainer():
        Xb, _ = train_background()
        return PipelineExplainer(model.stage1, model.stage1_key, Xb, output=1)

    con = top_contributions(stage1_explainer()(row)[0], 10)
    st.markdown(f"**Stage 1 ({PRETTY[model.stage1_key]}): top contributions**")
    st.bar_chart(con.set_index("feature")["contribution"], horizontal=True, color="#eb6834", height=300)
    st.dataframe(con, hide_index=True, width="stretch")
