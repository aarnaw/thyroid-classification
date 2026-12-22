"""
data_loader.py - read the raw CSV and check that it is the file we expect.

The checks fail loudly: if someone swaps in a different thyroid file, the project
stops instead of silently training on the wrong data.
"""
import pandas as pd

import config

EXPECTED_COLUMNS = (["age", "sex", "on_thyroxine", "query_on_thyroxine", "on_antithyroid_meds", "sick",
                     "pregnant", "thyroid_surgery", "I131_treatment", "query_hypothyroid", "query_hyperthyroid",
                     "lithium", "goitre", "tumor", "hypopituitary", "psych"]
                    + [x for c in config.LAB_COLS + ["TBG"] for x in (f"{c}_measured", c)]
                    + ["referral_source", "target", "patient_id"])


def load_raw(path=config.RAW_DATA) -> pd.DataFrame:
    """Load the UCI thyroid0387 data (Kaggle CSV export, 9,172 records)."""
    df = pd.read_csv(path)
    missing = set(EXPECTED_COLUMNS) - set(df.columns)
    if missing:
        raise ValueError(f"Raw file is missing columns: {sorted(missing)}")
    if len(df) != 9172:
        raise ValueError(f"Expected 9,172 records (UCI documentation), found {len(df)}")
    if df["patient_id"].duplicated().any():
        raise ValueError("patient_id should be unique in the raw file")
    return df[EXPECTED_COLUMNS]


def load_clean(path=config.CLEAN_DATA) -> pd.DataFrame:
    """Load the cleaned modelling table written by data_cleaning.save_clean()."""
    return pd.read_csv(path, dtype={"patient_id": str})


def features_and_target(df: pd.DataFrame):
    """Split the cleaned table into model inputs X and the 4-class target y (ids 0..3)."""
    X = df[config.FEATURE_COLS].copy()
    y = df["target_class"].map({c: i for i, c in enumerate(config.CLASS_NAMES)}).astype(int)
    return X, y
