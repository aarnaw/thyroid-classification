import numpy as np
import pandas as pd
import streamlit as st

from common import PRETTY, config, jsonf, load_bundle, page, test_data, train_background

page("Patient Prediction", "🧪")
from src.explainability import PipelineExplainer, plain_language, top_contributions  # noqa: E402
from src.prediction_pipeline import patient_frame  # noqa: E402

bundle = load_bundle()
model, meta = bundle["model"], bundle["meta"]

UNITS = {"TSH": "mIU/L", "T3": "nmol/L", "TT4": "nmol/L", "T4U": "ratio", "FTI": "index"}
HISTORY_LABELS = {"query_on_thyroxine": "Unsure whether on thyroxine", "sick": "Currently sick (other illness)",
                  "pregnant": "Pregnant", "query_hypothyroid": "Doctor suspects hypothyroidism",
                  "query_hyperthyroid": "Doctor suspects hyperthyroidism", "lithium": "Taking lithium",
                  "goitre": "Goitre", "tumor": "Tumour", "hypopituitary": "Hypopituitary", "psych": "Psychiatric condition"}
TREATMENT_LABELS = {"on_thyroxine": "On thyroxine", "on_antithyroid_meds": "On antithyroid medication",
                    "I131_treatment": "Had I-131 (radio-iodine) treatment", "thyroid_surgery": "Had thyroid surgery"}
# Age and TSH are REQUIRED (evidence: results/required_inputs.json). Nothing is pre-filled, so the app never
# silently assumes an age or a lab value.
DEFAULTS = {"age": None, "sex": "F", "referral_source": "other", **{k: False for k in HISTORY_LABELS},
            **{k: False for k in TREATMENT_LABELS}, **{f"has_{l}": l == "TSH" for l in config.LAB_COLS},
            **{l: None for l in config.LAB_COLS}}
for k, v in DEFAULTS.items():
    st.session_state.setdefault(k, v)


@st.cache_data
def lab_ranges():
    """1st-99th percentile of each lab among training patients (to flag unusual inputs)."""
    Xb, _ = train_background()
    return {lab: (Xb[lab].quantile(0.01), Xb[lab].median(), Xb[lab].quantile(0.99)) for lab in config.LAB_COLS}


@st.cache_resource(show_spinner="Preparing explanations...")
def explainers():
    Xb, yb = train_background()
    e1 = PipelineExplainer(model.stage1, model.stage1_key, Xb, output=1)
    e2 = {j: PipelineExplainer(model.stage2, model.stage2_key, Xb[yb.values > 0], output=j)
          for j in range(len(config.STAGE2_NAMES))}
    return e1, e2


DERIVED_FROM = {"T3_TT4_ratio": ["T3", "TT4"], "TSH_log_dev": ["TSH"], "TSH_category": ["TSH"]}


def mark_not_done(con, not_done):
    """Label contributions of tests that were not done, so the chart never implies a value was entered."""
    def label(f):
        if f in not_done:
            return f"{f} (not done)"
        if any(src in not_done for src in DERIVED_FROM.get(f, [])):
            return f"{f} (not available)"
        return f
    return con.assign(feature=con.feature.map(label))


def load_record(rec):
    for k in DEFAULTS:
        if k.startswith("has_"):
            lab = k[4:]
            v = rec.get(lab)
            ok = v is not None and not (isinstance(v, float) and np.isnan(v))
            st.session_state[k] = ok or lab == "TSH"          # TSH stays ticked: it is required
            st.session_state[lab] = float(v) if ok else None
        elif k in rec and k not in config.LAB_COLS:
            v = rec[k]
            if k == "age":
                st.session_state[k] = int(v) if not pd.isna(v) else None   # never assume an age
            elif k == "sex":
                st.session_state[k] = v if v in ("F", "M") else "unknown"
            elif k == "referral_source":
                st.session_state[k] = v
            else:
                st.session_state[k] = bool(v)
    for k in TREATMENT_LABELS:
        st.session_state[k] = False


st.title("Patient prediction")
BLANKS = model.stage1_key in config.READS_BLANKS
st.write("Enter what is known. **Age and TSH are required.** Untick any other lab test that was not done: the model "
         "learned from real patients who also skipped tests, and *which tests were ordered* is itself informative. "
         + ("Missing values are **never invented**: they stay blank for the screening model."
            if BLANKS else "This screening algorithm cannot read blanks, so it fills them with the training mean."))

with st.expander("Load an example: a real held-out test patient of each class", expanded=False):
    Xte, yte, _ = test_data()
    cols = st.columns(4)
    for c, name in enumerate(config.CLASS_NAMES):
        if cols[c].button(f"{name} patient", width="stretch"):
            idx = np.where((yte.values == c) & Xte["TSH"].notna().values & Xte["age"].notna().values)[0]  # meets the required inputs
            pick = idx[np.random.RandomState(st.session_state.get("ex_seed", 0) + c).randint(len(idx))]
            st.session_state["ex_seed"] = st.session_state.get("ex_seed", 0) + 1
            load_record(Xte.iloc[pick].to_dict())
            st.session_state["example_truth"] = name
            st.rerun()
    if st.session_state.get("example_truth"):
        st.caption(f"Loaded a test patient whose recorded diagnosis is **{st.session_state['example_truth']}**.")

c1, c2, c3 = st.columns([1, 1, 1.5])
with c1:
    st.subheader("Patient")
    st.number_input("Age (years) · required", min_value=1, max_value=100, key="age", placeholder="enter age")
    st.selectbox("Sex", ["F", "M", "unknown"], key="sex")
    st.selectbox("Referral source", config.REFERRAL_SOURCES, key="referral_source")
    st.subheader("Treatment history")
    for k, lab in TREATMENT_LABELS.items():
        st.checkbox(lab, key=k)
with c2:
    st.subheader("Medical history")
    for k, lab in HISTORY_LABELS.items():
        st.checkbox(lab, key=k)
with c3:
    st.subheader("Thyroid laboratory tests")
    for lab in config.LAB_COLS:
        a, b = st.columns([1, 2])
        has = a.checkbox(f"{lab} done" + (" · required" if lab == "TSH" else ""), key=f"has_{lab}",
                         disabled=(lab == "TSH"))
        b.number_input(f"{lab} ({UNITS[lab]})", min_value=0.0, step=0.1, format="%.3f", key=lab, disabled=not has)

if st.button("Predict", type="primary"):
    s = st.session_state
    if any(s[k] for k in TREATMENT_LABELS):
        st.info("**Out of scope.** This patient is already receiving thyroid treatment, so their blood tests reflect "
                "the treatment. The models were trained only on untreated patients and their output would not be valid.")
        st.stop()
    if s["pregnant"] and s["sex"] == "M":
        st.error("Inconsistent input: a male patient is marked as pregnant.")
        st.stop()
    req = jsonf("required_inputs.json") or {}
    tsh_note = ""
    if "TSH missing" in req:
        a, b = req["TSH present"], req["TSH missing"]
        tsh_note = (f" On the test set, without TSH the system caught {b['screening_recall']:.0%} of abnormal patients "
                    f"with {b['screening_precision']:.0%} precision (with TSH: {a['screening_recall']:.0%} and "
                    f"{a['screening_precision']:.0%}).")
    problems = []
    if s["age"] is None:
        problems.append("**Age is needed:** it is recorded for almost every training patient, so the model has "
                        "no experience without it.")
    if s["TSH"] is None:
        problems.append("**TSH is needed:** it is the first thyroid test any doctor orders." + tsh_note)
    for lab in config.LAB_COLS:
        if lab != "TSH" and s[f"has_{lab}"] and s[lab] is None:
            problems.append(f"**{lab}** is ticked as done but has no value. Enter it, or untick it.")
    if problems:
        st.error("This is needed before the model can assess the patient:\n\n" + "\n\n".join(f"- {p}" for p in problems))
        st.stop()
    labs = {lab: (s[lab] if s[f"has_{lab}"] else None) for lab in config.LAB_COLS}
    for lab, v in labs.items():                     # unusual values: warn, do not block
        if v is not None:
            lo, med, hi = lab_ranges()[lab]
            if v < lo or v > hi:
                st.warning(f"**{lab} = {v:g}** is {'lower' if v < lo else 'higher'} than 99% of training patients "
                           f"(typical value about {med:.3g}). Please double-check it; extreme values drive the prediction strongly.")
    if labs["FTI"] is not None and (labs["TT4"] is None or labs["T4U"] is None):
        st.warning("**FTI was entered without TT4 and/or T4U.** FTI is calculated from those two tests, so this "
                   "combination is very rare in the training data. Treat the result as unreliable; add TT4 and T4U if you have them.")
    elif labs["FTI"] is not None and labs["T4U"]:
        expected = labs["TT4"] / labs["T4U"]
        if abs(labs["FTI"] - expected) > 0.2 * expected:
            st.warning(f"**FTI = {labs['FTI']:g} doesn't match TT4 ÷ T4U = {expected:.1f}.** One value is probably mistyped.")
    record = {"age": s["age"], "sex": s["sex"], "referral_source": s["referral_source"],
              **{k: s[k] for k in HISTORY_LABELS},
              **labs}
    X = patient_frame(record)
    det = model.predict_details(X).iloc[0]
    e1, e2 = explainers()

    st.divider()
    left, right = st.columns([1, 1.25])
    with left:
        st.subheader("Stage 1 · screening")
        st.metric("Calibrated risk of a thyroid abnormality", f"{det.risk:.1%}",
                  help=f"{meta['calibration']} calibration of the {PRETTY[model.stage1_key]} score: among similar "
                       "training patients, roughly this share were abnormal.")
        st.progress(float(np.clip(det.risk, 0, 1)))
        if det.flagged:
            st.error(f"**Abnormal**: risk ≥ decision threshold {model.threshold:.1%}")
        else:
            st.success(f"**Normal**: risk below decision threshold {model.threshold:.1%}")
        st.caption(f"The threshold was chosen on out-of-fold training predictions to maximise recall while keeping "
                   f"precision ≥ {config.PRECISION_TARGET:.0%}.")
        missing = [l for l in config.LAB_COLS if labs[l] is None]
        calculated = "FTI" in missing and labs["TT4"] is not None and labs["T4U"] is not None
        not_done = [l for l in missing if not (l == "FTI" and calculated)]
        if not_done:
            st.info(f"**Not done:** {', '.join(not_done)}. " + (
                "No values were invented: the screening model treats them as \"not done\", which it learned from "
                "real patients who also skipped them." if BLANKS else
                "This screening algorithm cannot read blanks, so they were filled with the training mean."))
        if calculated:
            st.caption(f"FTI calculated exactly as TT4 ÷ T4U = {labs['TT4'] / labs['T4U']:.1f} (a formula, not a guess).")
    with right:
        st.subheader("Stage 2 · predicted condition")
        probs = pd.Series({c: det[f"p_{c}"] for c in config.STAGE2_NAMES})
        if det.flagged:
            st.markdown(f"### {det.prediction}")
        else:
            st.markdown("### Normal")
            st.caption("Stage 2 only runs for patients flagged abnormal. Its probabilities are shown below for information.")
        st.bar_chart(probs.rename("probability"), horizontal=True, color="#2a78d6", height=170)
        st.caption(f"{PRETTY[model.stage2_key]} trained on abnormal patients only. The predicted type is the highest "
                   "score; these Stage-2 scores rank the types but are not calibrated probabilities"
                   + (" (AdaBoost squeezes them into a narrow band)" if model.stage2_key == "adaboost" else "")
                   + ". 'Other' = abnormal results not caused by primary thyroid disease "
                   "(e.g. another illness, binding-protein changes).")

    st.subheader("Why? · feature contributions (SHAP)")
    a, b = st.columns(2)
    with a:
        ex = e1(X)[0]
        con = mark_not_done(top_contributions(ex, 8), not_done)
        st.markdown(f"**Stage 1 ({PRETTY[model.stage1_key]})**: towards Abnormal (+) or Normal (−)")
        st.bar_chart(con.set_index("feature")["contribution"], horizontal=True, color="#eb6834", height=260)
        for line in plain_language(con, "abnormal", "normal"):
            st.markdown("- " + line)
    with b:
        j = int(np.argmax(probs.values))
        ex2 = e2[j](X)[0]
        con2 = mark_not_done(top_contributions(ex2, 8), not_done)
        st.markdown(f"**Stage 2 ({PRETTY[model.stage2_key]})**: towards **{config.STAGE2_NAMES[j]}** (+) or away (−)")
        st.bar_chart(con2.set_index("feature")["contribution"], horizontal=True, color="#1baf7a", height=260)
        for line in plain_language(con2, config.STAGE2_NAMES[j], f"not {config.STAGE2_NAMES[j]}"):
            st.markdown("- " + line)
    st.caption(f"SHAP values computed by a {e1.kind} explainer on the exact preprocessed features that the model "
               f"receives (scale: {e1.scale}). Feature names ending in _measured say whether a test was ordered. "
               "Bars marked *(not done)* show how the **absence** of that test moved the prediction.")
    with st.expander("Model input after preprocessing (what the Stage-1 model actually sees)"):
        from src.preprocessing import preprocess_part
        st.dataframe(preprocess_part(model.stage1).transform(X).T.rename(columns={0: "value"}), width="stretch")
    flat_pred = config.CLASS_NAMES[int(bundle["flat"].predict(X)[0])]
    st.caption(f"For comparison, the flat 4-class {PRETTY[meta['flat_model']]} predicts: **{flat_pred}**.")
