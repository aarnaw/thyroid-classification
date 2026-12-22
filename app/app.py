"""
Home dashboard.  Run from the project folder:   streamlit run app/app.py   (or: python run_app.py)
"""
import streamlit as st

from common import PRETTY, SPECS, csv, jsonf, load_bundle, page

page("Home")
bundle = load_bundle()
meta = bundle["meta"]

st.title("Thyroid Disease Prediction and Classification")
st.markdown("##### Using 10 machine-learning algorithms in a two-stage screening → typing system")

st.markdown("""
**Objective.** From a patient's age, sex, medical history, referral source and thyroid blood tests, predict whether the
thyroid is functioning normally and, if not, which disorder is most likely: **Hypothyroid**, **Hyperthyroid** or
**Other** (non-thyroidal illness, binding-protein changes, discordant results). Ten algorithms are compared at every stage, and
the two-stage design is compared with a conventional flat 4-class classifier.
""")

final = csv("final_comparison.csv", index_col=0)
s1 = jsonf("stage1_selection.json")
s2 = jsonf("stage2_selection.json")
flat_sel = jsonf("flat_selection.json")
two_name = [i for i in final.index if i.startswith("Two-stage")][0]
flat_name = [i for i in final.index if i.startswith("Flat")][0]

c = st.columns(4)
c[0].metric("Untreated patients modelled", f"{meta['n_train'] + meta['n_test']:,}")
c[1].metric("Two-stage macro-F1 (test)", f"{final.loc[two_name, 'macro_f1']:.3f}")
c[2].metric("Abnormal patients caught (test)", f"{final.loc[two_name, 'screening_recall']:.1%}")
c[3].metric("Flat model macro-F1 (test)", f"{final.loc[flat_name, 'macro_f1']:.3f}")

st.subheader("Model architecture")
st.graphviz_chart(f"""
digraph G {{
  rankdir=LR; node [shape=box, style="rounded,filled", fillcolor="#f4f8fd", color="#86b6ef", fontname="Helvetica", fontsize=11];
  edge [color="#52514e", fontname="Helvetica", fontsize=10];
  in [label="Patient record\\nage, sex, history,\\nreferral, labs (may be missing)", fillcolor="#fcfcfb", color="#c9c8c2"];
  pre [label="Preprocessing\\n(fitted on training data only)\\nFTI = TT4/T4U, blanks kept\\n(no invented lab values), one-hot,\\nclinical features"];
  s1 [label="Stage 1: {PRETTY[s1['best']]}\\nNormal vs Abnormal"];
  cal [label="{meta['calibration'].title()} calibration\\nrisk ≥ {meta['threshold']['threshold']:.3f}?"];
  n [label="Normal", fillcolor="#eeeeec", color="#a9a8a1"];
  s2 [label="Stage 2: {PRETTY[s2['best']]}\\nHypo / Hyper / Other"];
  out [label="Hypothyroid | Hyperthyroid | Other", fillcolor="#fdefe8", color="#eb6834"];
  in -> pre -> s1 -> cal; cal -> n [label="no"]; cal -> s2 [label="yes"]; s2 -> out;
}}
""")
st.caption(f"Comparison system: one flat 4-class {PRETTY[flat_sel['best']]} classifier trained on the same features.")

st.subheader("Dataset at a glance")
ov = csv("dataset_overview.csv")
left, right = st.columns([1, 1.2])
left.dataframe(ov, hide_index=True, width="stretch")
split = csv("split_summary.csv", index_col=0)
right.dataframe(split, width="stretch")
right.caption("Stratified 80/20 split: every class keeps the same share in training and test data.")

st.subheader("The ten algorithms")
cols = st.columns(2)
for i, (k, spec) in enumerate(SPECS.items()):
    with cols[i % 2]:
        st.markdown(f"<div class='card'><h4>{i + 1}. {spec.name} "
                    f"<span class='pill'>{spec.family}</span>"
                    f"<span class='pill'>{'scaled profile' if spec.needs_scaling else 'tree profile'}</span></h4>"
                    f"<div class='muted'>{spec.how_it_works}</div></div>", unsafe_allow_html=True)

st.info("Use the pages in the sidebar: **Patient Prediction**, **Model Comparison**, **Preprocessing Analysis**, "
        "**Model Explainability** and **Project Information**.")
