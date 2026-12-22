"""Shared helpers for every page of the Streamlit app: paths, cached loaders, styling, disclaimer."""
import json
import sys
from pathlib import Path

import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import config  # noqa: E402
from src.model_definitions import SPECS  # noqa: E402,F401  (joblib needs the classes importable)

RESULTS, FIGURES = config.RESULTS_DIR, config.FIGURES_DIR
PRETTY = {k: s.name for k, s in SPECS.items()}

CSS = """
<style>
.block-container {padding-top: 2rem; max-width: 1200px;}
div[data-testid="stMetricValue"] {font-size: 1.7rem;}
.card {border: 1px solid #e6e5e0; border-radius: 10px; padding: 0.9rem 1.1rem; background: #fcfcfb; margin-bottom: .6rem;}
.card h4 {margin: 0 0 .3rem 0; font-size: 1rem;}
.muted {color: #52514e; font-size: .9rem;}
.pill {display:inline-block; padding: 2px 10px; border-radius: 999px; font-size: .8rem; border: 1px solid #c9c8c2; margin-right: 4px;}
</style>
"""

DISCLAIMER = ("**Academic demonstration only.** This model was trained on 1980s data from one Australian laboratory. "
              "It is not clinically validated and is **not a substitute for professional medical diagnosis**.")


def page(title, icon="🩺"):
    st.set_page_config(page_title=f"{title} | Thyroid ML", page_icon=icon, layout="wide")
    st.markdown(CSS, unsafe_allow_html=True)
    with st.sidebar:
        st.caption("Thyroid Disease Prediction and Classification Using 10 ML Algorithms")
        st.warning(DISCLAIMER, icon="⚠️")


@st.cache_resource(show_spinner="Loading the trained models...")
def load_bundle():
    import joblib
    if not config.FINAL_MODEL_FILE.exists():
        st.error("No trained model found. Run `python train.py` first.")
        st.stop()
    return joblib.load(config.FINAL_MODEL_FILE)


@st.cache_data
def csv(name, **kw):
    path = RESULTS / name
    return pd.read_csv(path, **kw) if path.exists() else None


@st.cache_data
def jsonf(name):
    path = RESULTS / name
    return json.load(open(path)) if path.exists() else None


def fig(folder, name, caption=None):
    path = FIGURES / folder / f"{name}.png"
    if path.exists():
        st.image(str(path), caption=caption, width="stretch")
    else:
        st.info(f"Figure {folder}/{name}.png not generated yet.")


@st.cache_data
def test_data():
    """Held-out test patients (for the explainability page)."""
    from src.data_loader import features_and_target, load_clean
    clean = load_clean()
    split = pd.read_csv(config.SPLIT_FILE, dtype={"patient_id": str})
    clean = clean.merge(split, on="patient_id")
    te = clean[clean.split == "test"].reset_index(drop=True)
    X, y = features_and_target(te)
    return X, y, te


@st.cache_data
def train_background(n=300):
    from src.data_loader import features_and_target, load_clean
    clean = load_clean()
    split = pd.read_csv(config.SPLIT_FILE, dtype={"patient_id": str})
    clean = clean.merge(split, on="patient_id")
    tr = clean[clean.split == "train"].reset_index(drop=True)
    X, y = features_and_target(tr)
    return X, y


def fmt_table(df, digits=3):
    num = df.select_dtypes("number").columns
    return df.style.format({c: f"{{:.{digits}f}}" for c in num})
