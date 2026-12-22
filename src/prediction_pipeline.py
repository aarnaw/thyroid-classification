"""
prediction_pipeline.py - the final two-stage system, exactly as saved and as used by the app.

    patient row -> Stage-1 pipeline (preprocess + model) -> raw score -> calibrator -> risk
                -> risk >= threshold ?  no  -> "Normal"
                                        yes -> Stage-2 pipeline -> Hypothyroid / Hyperthyroid / Other

Both pipelines contain their own fitted preprocessing, so the app applies the identical
transformations used in training ("no training/serving skew").
"""
import numpy as np
import pandas as pd

import config
from src.model_definitions import scores_for


class TwoStageModel:
    def __init__(self, stage1, calibrator, threshold, stage2, stage1_key, stage2_key):
        self.stage1, self.calibrator, self.threshold = stage1, calibrator, float(threshold)
        self.stage2, self.stage1_key, self.stage2_key = stage2, stage1_key, stage2_key

    # ---- Stage 1
    def raw_score(self, X):
        s, _ = scores_for(self.stage1, X)
        return s[:, 1] if s.ndim == 2 else s

    def risk(self, X):
        return self.calibrator.predict(self.raw_score(X))

    def screen(self, X):
        return (self.risk(X) >= self.threshold).astype(int)

    # ---- Stage 2
    def type_probabilities(self, X):
        return np.asarray(self.stage2.predict_proba(X))

    def predict(self, X) -> np.ndarray:
        """4-class ids: 0 Normal, 1 Hypothyroid, 2 Hyperthyroid, 3 Other."""
        flagged = self.screen(X).astype(bool)
        out = np.zeros(len(X), dtype=int)
        if flagged.any():
            out[flagged] = np.asarray(self.stage2.predict(X[flagged])).astype(int) + 1
        return out

    def predict_details(self, X) -> pd.DataFrame:
        risk = self.risk(X)
        probs = self.type_probabilities(X)
        pred = self.predict(X)
        df = pd.DataFrame({"risk": risk, "flagged": risk >= self.threshold,
                           "prediction": [config.CLASS_NAMES[i] for i in pred]}, index=X.index)
        for j, c in enumerate(config.STAGE2_NAMES):
            df[f"p_{c}"] = probs[:, j]
        return df


def patient_frame(record: dict) -> pd.DataFrame:
    """Build a one-row model input from a form. Missing labs -> NaN (the pipeline imputes them, and the
    '<lab>_measured' flag records that the test was not ordered)."""
    row = {"age": record.get("age", np.nan), "sex": record.get("sex"),
           "referral_source": record.get("referral_source", "other")}
    for c in config.HISTORY_COLS:
        row[c] = int(bool(record.get(c, 0)))
    for lab in config.LAB_COLS:
        v = record.get(lab)
        v = np.nan if v is None or (isinstance(v, float) and np.isnan(v)) else float(v)
        row[lab] = v
        row[f"{lab}_measured"] = int(not np.isnan(v))
    if row["sex"] not in ("F", "M"):
        row["sex"] = np.nan
    if row["age"] is not None and not np.isnan(row["age"]) and row["age"] > config.MAX_PLAUSIBLE_AGE:
        row["age"] = np.nan                     # same rule as data cleaning
    if row["pregnant"] and pd.isna(row["sex"]):
        row["sex"] = "F"                        # same logical rule as data cleaning
    return pd.DataFrame([row])[config.FEATURE_COLS]
