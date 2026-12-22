"""
data_cleaning.py - turn the raw UCI file into the modelling table.

Golden rule of this file: every step is a FIXED RULE applied to one row at a time
(e.g. "an age above 100 is impossible"). Nothing here learns a number from the data
(no means, no medians), so running it before the train/test split cannot leak
information from the test set. Anything that learns from data lives in
preprocessing.py and is fitted inside each cross-validation fold.

Every decision is written to a CleaningLog so it can be reported and defended.
"""
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

import config

FUNCTION_GROUPS = ("Hypothyroid", "Hyperthyroid")


# ============================================================================= labels
def diagnosis_to_class(code: str) -> str:
    """Map one raw UCI diagnosis string to a functional class.

    Rules (from the UCI thyroid0387.names file and clinical priority):
      '-'      -> Normal ("no condition requiring comment")
      'X|Y'    -> UCI: "consistent with X, but more likely Y"  -> use Y
      'GK' etc -> several conditions; the THYROID FUNCTION finding (hypo/hyper) wins,
                  because that is what the blood tests and the treatment decision are about
      L..Q     -> codes describing a treatment status -> 'Treatment' (not one of our 4 classes)
      I,J,K,R,S,T -> 'Other' (binding-protein changes, non-thyroidal illness, discordant results)
    """
    code = str(code).strip()
    if code == "-":
        return "Normal"
    if "|" in code:
        code = code.split("|")[-1]
    groups = {config.UCI_CODES[ch][1] for ch in code if ch in config.UCI_CODES}
    if not groups or any(ch not in config.UCI_CODES for ch in code):
        return "Unmappable"
    if {"Hypothyroid", "Hyperthyroid"} <= groups:
        return "Unmappable"                      # contradictory; checked, never occurs in this file
    for g in FUNCTION_GROUPS:
        if g in groups:
            return g
    if "Treatment" in groups:
        return "Treatment"
    return "Other"


def _tf_to_int(s: pd.Series) -> pd.Series:
    mapped = s.map({"t": 1, "f": 0})
    if mapped.isna().any():
        raise ValueError(f"column {s.name} has values other than t/f: {s[mapped.isna()].unique()[:5]}")
    return mapped.astype(int)


def is_on_treatment(df: pd.DataFrame) -> pd.Series:
    """Scope rule based on MEDICATION / TREATMENT HISTORY (known before diagnosis), not on the label."""
    return (df[config.TREATMENT_COLS] == "t").any(axis=1)


# ============================================================================= cleaning log
@dataclass
class CleaningLog:
    steps: list = field(default_factory=list)

    def add(self, step, rows_before, rows_after, reason, detail=""):
        self.steps.append({"step": step, "rows_before": rows_before, "rows_after": rows_after,
                           "rows_removed": rows_before - rows_after, "reason": reason, "detail": detail})

    def to_frame(self) -> pd.DataFrame:
        return pd.DataFrame(self.steps)


# ============================================================================= main cleaning
def clean_dataset(raw: pd.DataFrame):
    """Return (clean_df, log). clean_df has the model input columns + target columns + patient_id."""
    log = CleaningLog()
    df = raw.copy()
    n = len(df)

    # 1. labels -------------------------------------------------------------------------------
    df["target_class"] = df["target"].map(diagnosis_to_class)
    if (df["target_class"] == "Unmappable").any():
        bad = df.loc[df["target_class"] == "Unmappable", "target"].unique()
        raise ValueError(f"Unmappable diagnosis codes: {bad}")
    log.add("Map UCI diagnosis codes to functional classes", n, n,
            "4 classes by thyroid function; X|Y -> Y; hypo/hyper win in multi-code diagnoses",
            df["target_class"].value_counts().to_dict().__repr__())

    # 2. scope: untreated patients only (decided by treatment history, NOT by the label) ------
    treated = is_on_treatment(df)
    treated_detail = {c: int((df[c] == "t").sum()) for c in config.TREATMENT_COLS}
    treated_labels = df.loc[treated, "target_class"].value_counts().to_dict()
    df = df[~treated]
    log.add("Remove patients already receiving thyroid treatment", n, len(df),
            "Flags on_thyroxine / on_antithyroid_meds / I131_treatment / thyroid_surgery; their labs reflect "
            "the treatment, and they already have a diagnosis",
            f"per flag {treated_detail}; labels of removed patients {treated_labels}")
    n = len(df)

    # 3. records with a treatment-status label but no treatment flag ---------------------------
    contradictory = df["target_class"] == "Treatment"
    codes = df.loc[contradictory, "target"].value_counts().to_dict()
    df = df[~contradictory]
    log.add("Remove untreated records whose label is a treatment-status code (L-Q)", n, len(df),
            "Label says 'on treatment' while every treatment flag says 'no': the target cannot be mapped to one "
            "of the 4 classes and the record contradicts itself (data-quality issue, reported, not guessed)",
            f"codes {codes}")
    n = len(df)

    # 4. exact duplicates -----------------------------------------------------------------------
    dup_cols = [c for c in raw.columns if c != "patient_id"]
    dups = df.duplicated(dup_cols, keep="first")
    df = df[~dups]
    log.add("Remove exact duplicate records", n, len(df),
            "Identical in every original field except patient_id; a copy in both train and test inflates scores")
    n = len(df)

    # 5. impossible ages -> missing (the row's labs and diagnosis are still valid) -------------
    bad_age = df["age"] > config.MAX_PLAUSIBLE_AGE
    ages = df.loc[bad_age, "age"].tolist()
    df.loc[bad_age, "age"] = np.nan
    log.add("Set impossible ages (> 100) to missing", n, n,
            "Data-entry errors (e.g. 65,526); set to NaN (left blank for models that read blanks, mean-filled for the others), "
            "instead of deleting a row whose lab results are valid", f"values {ages}")

    # 6. logically identifiable sex ---------------------------------------------------------------
    preg_no_sex = (df["pregnant"] == "t") & df["sex"].isna()
    preg_male = int(((df["pregnant"] == "t") & (df["sex"] == "M")).sum())
    df.loc[preg_no_sex, "sex"] = "F"
    log.add("Pregnant patient with missing sex -> female", n, n,
            "Logical deduction supported by the record itself (not a statistical guess)",
            f"{int(preg_no_sex.sum())} records corrected; pregnant & male contradictions found: {preg_male}")

    # 7. consistency of the '<lab>_measured' flags --------------------------------------------
    mismatch = {c: int(((df[f"{c}_measured"] == "t") != df[c].notna()).sum()) for c in config.LAB_COLS}
    log.add("Check '<lab>_measured' flags against the values", n, n,
            "The flags are exact missing-value indicators (test ordered or not); kept as features",
            f"mismatches per lab {mismatch}")

    # 8. drop columns that cannot or must not be features ----------------------------------------
    tbg_missing = df["TBG"].isna().mean()
    log.add("Drop TBG and TBG_measured", n, n,
            f"TBG is missing for {tbg_missing:.1%} of in-scope patients; imputing it would invent data")
    log.add("Drop the 4 treatment columns", n, n, "Constant ('f') after the scope rule, so they carry no information")
    log.add("Exclude patient_id from features", n, n,
            "An identifier has no medical meaning; kept only as a record key")

    # 9. types: t/f -> 0/1 ------------------------------------------------------------------------
    out = pd.DataFrame(index=df.index)
    out["patient_id"] = df["patient_id"].astype(str)
    out["age"] = df["age"].astype(float)
    out["sex"] = df["sex"]
    out["referral_source"] = df["referral_source"].astype(str)
    for c in config.HISTORY_COLS:
        out[c] = _tf_to_int(df[c])
    for c in config.LAB_COLS:
        out[c] = pd.to_numeric(df[c], errors="coerce").astype(float)
        out[f"{c}_measured"] = _tf_to_int(df[f"{c}_measured"])
    out["target_code"] = df["target"]
    out["target_class"] = df["target_class"]
    out = out.reset_index(drop=True)
    log.add("Final modelling table", len(out), len(out), "t/f -> 1/0; numeric labs as floats",
            out["target_class"].value_counts().to_dict().__repr__())
    return out, log


# ============================================================================= reports
COLUMN_MEANINGS = {
    "age": "Age in years", "sex": "Sex (F / M)",
    "on_thyroxine": "Currently taking thyroxine (thyroid hormone)", "query_on_thyroxine": "Unsure whether on thyroxine",
    "on_antithyroid_meds": "Taking antithyroid medication", "sick": "Patient reports being sick",
    "pregnant": "Pregnant", "thyroid_surgery": "History of thyroid surgery", "I131_treatment": "Radio-iodine (I-131) treatment",
    "query_hypothyroid": "Referring doctor suspects hypothyroidism", "query_hyperthyroid": "Referring doctor suspects hyperthyroidism",
    "lithium": "Taking lithium (affects the thyroid)", "goitre": "Goitre (enlarged thyroid)", "tumor": "Tumour",
    "hypopituitary": "Under-active pituitary gland", "psych": "Psychiatric condition",
    "TSH": "Thyroid-stimulating hormone (mIU/L)", "T3": "Triiodothyronine (nmol/L)", "TT4": "Total thyroxine (nmol/L)",
    "T4U": "Thyroxine uptake (binding-capacity ratio)", "FTI": "Free thyroxine index = TT4 / T4U",
    "TBG": "Thyroxine-binding globulin", "referral_source": "Unit / hospital that referred the sample",
    "target": "UCI diagnosis letter code", "patient_id": "Record id (YYMMDD + sequence)",
}


def data_dictionary(raw: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for c in raw.columns:
        base = c[:-9] if c.endswith("_measured") else c
        if c in config.TREATMENT_COLS:
            role = "scope rule only (dropped)"
        elif c in ("TBG", "TBG_measured"):
            role = "dropped (96 % missing)"
        elif c == "patient_id":
            role = "identifier (not a feature)"
        elif c == "target":
            role = "target"
        else:
            role = "feature"
        if c.endswith("_measured"):
            kind, meaning = "boolean", f"Whether {base} was measured (test ordered)"
        elif raw[c].dtype == object and set(raw[c].dropna().unique()) <= {"t", "f"}:
            kind, meaning = "boolean", COLUMN_MEANINGS.get(c, c)
        elif c in ("sex", "referral_source", "target"):
            kind, meaning = "categorical", COLUMN_MEANINGS.get(c, c)
        else:
            kind, meaning = "numerical", COLUMN_MEANINGS.get(c, c)
        rows.append({"column": c, "type": kind, "role": role, "meaning": meaning,
                     "n_missing": int(raw[c].isna().sum()), "pct_missing": round(raw[c].isna().mean() * 100, 1),
                     "n_unique": int(raw[c].nunique()), "example": raw[c].dropna().iloc[0] if raw[c].notna().any() else None})
    return pd.DataFrame(rows)


def missing_report(df: pd.DataFrame, by="target_class") -> pd.DataFrame:
    cols = ["age", "sex"] + config.LAB_COLS
    tbl = df.groupby(by)[cols].apply(lambda d: d.isna().mean() * 100).round(1)
    tbl.loc["ALL"] = (df[cols].isna().mean() * 100).round(1)
    return tbl.reindex(config.CLASS_NAMES + ["ALL"])


def save_clean(df: pd.DataFrame, log: CleaningLog, raw: pd.DataFrame):
    config.PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    config.RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    df.to_csv(config.CLEAN_DATA, index=False)
    log.to_frame().to_csv(config.RESULTS_DIR / "cleaning_summary.csv", index=False)
    data_dictionary(raw).to_csv(config.RESULTS_DIR / "data_dictionary.csv", index=False)
    missing_report(df).to_csv(config.RESULTS_DIR / "missing_value_report.csv")
    codes = (raw.assign(cls=raw["target"].map(diagnosis_to_class)).groupby(["target", "cls"]).size()
             .rename("records").reset_index().sort_values("records", ascending=False))
    codes.to_csv(config.RESULTS_DIR / "diagnosis_code_mapping.csv", index=False)
