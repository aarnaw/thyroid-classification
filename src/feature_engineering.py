"""
feature_engineering.py - clinically motivated features.

Both transformers here are STATELESS: they apply a fixed formula to each row and never look
at the target (y is accepted only because scikit-learn passes it). So they cannot leak label
information, and they behave identically in training, cross-validation and the app.

Feature reference (formula -> why it might help):
  FTI (recomputed)  FTI = TT4 / T4U where FTI is missing but TT4 and T4U exist
                    -> FTI is defined by this formula, so an exact value beats any statistical guess
  T3_TT4_ratio      T3 / TT4
                    -> T3-dominant hyperthyroidism raises T3 more than T4; low-T3 illness lowers it
  TSH_category      -1 if TSH < 0.4, +1 if TSH > 4.0, else 0   (adult reference interval, mIU/L)
                    -> the first rule a clinician applies
  TSH_log_dev       max(ln(TSH/4.0), 0) + max(ln(0.4/TSH), 0)
                    -> distance OUTSIDE the normal range in either direction, on a log scale; it turns the
                       U-shaped "too low OR too high is bad" pattern into one increasing number,
                       which a linear model (Logistic Regression, linear SVM) can use
  age_group         0: <20, 1: 20-39, 2: 40-59, 3: 60+
                    -> thyroid disease prevalence changes with age; also the fairness grouping
  n_tests_ordered   sum of the five '<lab>_measured' flags
                    -> how many tests the doctor ordered = a proxy for clinical suspicion
  n_queries         query_hypothyroid + query_hyperthyroid + query_on_thyroxine
                    -> number of thyroid suspicions written on the referral
  n_risk_flags      goitre + tumor + hypopituitary + psych + lithium + sick
                    -> number of other conditions that affect the thyroid or its tests
"""
import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin

import config

ENGINEERED = ["T3_TT4_ratio", "TSH_category", "TSH_log_dev", "age_group", "n_tests_ordered", "n_queries", "n_risk_flags"]
CONTINUOUS_ENGINEERED = ["T3_TT4_ratio", "TSH_log_dev"]


class _Stateless(TransformerMixin, BaseEstimator):
    def fit(self, X, y=None):
        self.n_features_in_ = X.shape[1]
        self.feature_names_out_ = list(self.transform(X.iloc[:1]).columns)
        return self

    def get_feature_names_out(self, input_features=None):
        return np.asarray(self.feature_names_out_, dtype=object)


class FTIRecompute(_Stateless):
    """Fill a missing FTI exactly from its definition FTI = TT4 / T4U (before any imputation)."""

    def __init__(self, enabled=True):
        self.enabled = enabled

    def transform(self, X):
        X = X.copy()
        if self.enabled:
            m = X["FTI"].isna() & X["TT4"].notna() & X["T4U"].notna() & (X["T4U"] > 0)
            X.loc[m, "FTI"] = X.loc[m, "TT4"] / X.loc[m, "T4U"]
            # FTI_measured stays 0 for these rows: it records whether the doctor ORDERED the test.
        return X


class ClinicalFeatures(_Stateless):
    """Adds the engineered features listed at the top of this file. A feature built from a blank value
    stays blank (e.g. no TSH -> no TSH_category), so nothing is invented here either."""

    def __init__(self, enabled=True):
        self.enabled = enabled

    def transform(self, X):
        X = X.copy()
        if not self.enabled:
            return X
        tsh = X["TSH"].clip(lower=1e-3)
        X["T3_TT4_ratio"] = X["T3"] / X["TT4"].clip(lower=1e-3)
        X["TSH_category"] = np.where(X["TSH"].isna(), np.nan, np.select(          # blank TSH -> blank category
            [X["TSH"] < config.TSH_LOW, X["TSH"] > config.TSH_HIGH], [-1.0, 1.0], 0.0))
        X["TSH_log_dev"] = (np.maximum(np.log(tsh / config.TSH_HIGH), 0)
                            + np.maximum(np.log(config.TSH_LOW / tsh), 0))
        X["age_group"] = np.where(X["age"].isna(), np.nan, np.digitize(X["age"], config.AGE_BINS)).astype(float)
        measured = [c for c in config.MEASURED_COLS if c in X.columns]
        if measured:                          # only when the missing-test indicators are kept
            X["n_tests_ordered"] = X[measured].sum(axis=1)
        X["n_queries"] = X[["query_hypothyroid", "query_hyperthyroid", "query_on_thyroxine"]].sum(axis=1)
        X["n_risk_flags"] = X[["goitre", "tumor", "hypopituitary", "psych", "lithium", "sick"]].sum(axis=1)
        return X


def age_group_labels(age: pd.Series) -> pd.Series:
    """Readable age groups for fairness tables ('unknown' when age is missing)."""
    g = pd.cut(age, [-np.inf] + config.AGE_BINS + [np.inf], right=False, labels=config.AGE_GROUP_NAMES)
    return g.astype(str).replace("nan", "unknown")
