"""
preprocessing.py - the configurable, leakage-safe preprocessing pipeline.

One PrepConfig describes every choice (imputer, outliers, transform, scaler, feature
selection, imbalance handling). make_preprocessor(cfg) turns it into a scikit-learn
Pipeline whose order is:

    FTI recompute -> imputation (or none: blanks stay blank) + encoding -> clinical features
                  -> outlier handling -> skew transform -> scaling -> feature selection

Every step that LEARNS something (imputer values, encoder categories, IQR fences,
Yeo-Johnson lambdas, scaler statistics, selected features) is a transformer, so whenever
the pipeline is fitted on a cross-validation training fold, nothing is learned from the
validation fold. SMOTE (if chosen) is added after preprocessing in an imbalanced-learn
Pipeline, so it only ever sees training rows.
"""
from dataclasses import asdict, dataclass, replace

import numpy as np
import pandas as pd
from imblearn.over_sampling import SMOTE
from imblearn.pipeline import Pipeline as ImbPipeline
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.experimental import enable_iterative_imputer  # noqa: F401
from sklearn.feature_selection import RFE, chi2, f_classif, mutual_info_classif
from sklearn.impute import IterativeImputer, KNNImputer, SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import MinMaxScaler, OneHotEncoder, PowerTransformer, RobustScaler, StandardScaler

import config
from src.feature_engineering import CONTINUOUS_ENGINEERED, ClinicalFeatures, FTIRecompute

IMPUTERS = ["none", "mean", "median", "knn", "iterative"]   # "none" = blanks stay blank
OUTLIERS = ["none", "iqr_clip", "winsorize"]
TRANSFORMS = ["none", "log", "yeo-johnson"]
SCALERS = ["none", "standard", "minmax", "robust"]
SELECTORS = ["none", "mutual_info", "anova", "chi2", "rfe", "l1", "rf_importance", "consensus"]
IMBALANCE = ["none", "class_weight", "smote"]


@dataclass(frozen=True)
class PrepConfig:
    imputer: str = "median"
    missing_indicators: bool = True     # keep the '<lab>_measured' flags
    recompute_fti: bool = True
    engineer: bool = True
    outliers: str = "none"
    transform: str = "none"
    scaler: str = "standard"
    selection: str = "none"
    n_features: int = 15                # k for single selection methods
    min_votes: int = 3                  # consensus: kept if >= 3 of 6 methods nominate the feature
    imbalance: str = "none"

    def with_(self, **kw):
        return replace(self, **kw)

    def key(self) -> tuple:
        """Everything that changes the transformed data (imbalance is applied later)."""
        d = asdict(self)
        d.pop("imbalance")
        return tuple(sorted(d.items()))

    def as_dict(self):
        return asdict(self)


# ============================================================================= small transformers
class _Named(TransformerMixin, BaseEstimator):
    def get_feature_names_out(self, input_features=None):
        return np.asarray(self.feature_names_out_, dtype=object)


class DropColumns(_Named):
    def __init__(self, columns=()):
        self.columns = columns

    def fit(self, X, y=None):
        self.feature_names_out_ = [c for c in X.columns if c not in set(self.columns)]
        return self

    def transform(self, X):
        return X[self.feature_names_out_]


class StandardisedKNNImputer(_Named):
    """KNN imputation on standardised values (otherwise TT4 ~100 would swamp T4U ~1 in the distance)."""

    def __init__(self, n_neighbors=5):
        self.n_neighbors = n_neighbors

    def fit(self, X, y=None):
        X = pd.DataFrame(X)
        self.mu_, self.sd_ = X.mean(), X.std().replace(0, 1).fillna(1)
        self.imp_ = KNNImputer(n_neighbors=self.n_neighbors).fit((X - self.mu_) / self.sd_)
        self.feature_names_out_ = list(X.columns)
        return self

    def transform(self, X):
        X = pd.DataFrame(X)
        Z = self.imp_.transform((X - self.mu_) / self.sd_)
        return pd.DataFrame(Z * self.sd_.values + self.mu_.values, columns=X.columns, index=X.index)


class SexKeepBlank(_Named):
    """sex -> sex_M (1 = male, 0 = female). Used with imputer='none': a missing sex stays blank, no guessing.
    Produces the same column name as the one-hot encoder used with the filling imputers."""

    def fit(self, X, y=None):
        self.feature_names_out_ = ["sex_M"]
        return self

    def transform(self, X):
        s = pd.DataFrame(X).iloc[:, 0]
        return pd.DataFrame({"sex_M": s.map({"M": 1.0, "F": 0.0}).astype(float)}, index=s.index)


def _continuous(X):
    return [c for c in config.NUMERIC_COLS + CONTINUOUS_ENGINEERED if c in X.columns]


class OutlierHandler(_Named):
    """'none' | 'iqr_clip' (cap at Q1-1.5*IQR / Q3+1.5*IQR) | 'winsorize' (cap at 1st / 99th percentile).
    Fences are learned on training rows only. Values are CAPPED, never deleted."""

    def __init__(self, method="none"):
        self.method = method

    def fit(self, X, y=None):
        self.cols_ = _continuous(X)
        q = X[self.cols_]
        if self.method == "iqr_clip":
            q1, q3 = q.quantile(0.25), q.quantile(0.75)
            self.lo_, self.hi_ = q1 - 1.5 * (q3 - q1), q3 + 1.5 * (q3 - q1)
        elif self.method == "winsorize":
            self.lo_, self.hi_ = q.quantile(0.01), q.quantile(0.99)
        self.feature_names_out_ = list(X.columns)
        return self

    def transform(self, X):
        if self.method == "none":
            return X
        X = X.copy()
        X[self.cols_] = X[self.cols_].clip(self.lo_, self.hi_, axis=1)
        return X


class SkewTransformer(_Named):
    """'none' | 'log' (log1p of the non-negative lab values) | 'yeo-johnson' (power transform learned per column)."""

    def __init__(self, method="none"):
        self.method = method

    def fit(self, X, y=None):
        self.cols_ = _continuous(X)
        self.log_cols_ = [c for c in self.cols_ if c in config.LAB_COLS + ["T3_TT4_ratio"]]
        if self.method == "yeo-johnson":
            self.pt_ = PowerTransformer(method="yeo-johnson", standardize=False).fit(X[self.cols_])
        self.feature_names_out_ = list(X.columns)
        return self

    def transform(self, X):
        if self.method == "none":
            return X
        X = X.copy()
        if self.method == "log":
            X[self.log_cols_] = np.log1p(X[self.log_cols_].clip(lower=0))
        else:
            X[self.cols_] = self.pt_.transform(X[self.cols_])
        return X


class FeatureSelector(_Named):
    """Six selection methods + a consensus vote. Fitted on training rows only (inside each CV fold).

    filter   : mutual_info (any dependence), anova (F-test on means), chi2 (on min-max scaled values)
    wrapper  : rfe (recursive feature elimination with logistic regression)
    embedded : l1 (lasso logistic regression), rf_importance (random-forest impurity importance)
    consensus: keep a feature nominated by at least `min_votes` of the six methods
    """
    METHODS = ["mutual_info", "anova", "chi2", "rfe", "l1", "rf_importance"]

    def __init__(self, method="none", k=15, min_votes=3, random_state=config.SEED):
        self.method, self.k, self.min_votes, self.random_state = method, k, min_votes, random_state

    def _nominate(self, method, X, Z, y, k):
        cols = np.asarray(X.columns)
        if method == "mutual_info":
            s = mutual_info_classif(X.values, y, random_state=self.random_state)
        elif method == "anova":
            with np.errstate(divide="ignore", invalid="ignore"):   # constant columns give 0/0 -> scored 0
                s = np.nan_to_num(f_classif(X.values, y)[0])
        elif method == "chi2":
            s = np.nan_to_num(chi2(MinMaxScaler().fit_transform(X.values), y)[0])
        elif method == "rfe":
            r = RFE(LogisticRegression(max_iter=3000), n_features_to_select=k, step=2).fit(Z, y)
            return set(cols[r.support_])
        elif method == "l1":
            lr = LogisticRegression(solver="saga", l1_ratio=1.0, C=0.05, max_iter=5000,
                                    random_state=self.random_state).fit(Z, y)
            s = np.abs(np.atleast_2d(lr.coef_)).sum(axis=0)
            nz = s > 1e-8
            order = np.argsort(-s)
            return set(cols[[i for i in order if nz[i]][:k]])
        elif method == "rf_importance":
            s = RandomForestClassifier(n_estimators=200, random_state=self.random_state,
                                       n_jobs=config.N_JOBS).fit(X.values, y).feature_importances_
        else:
            raise ValueError(method)
        return set(cols[np.argsort(-s)[:k]])

    def fit(self, X, y):
        cols = list(X.columns)
        if self.method == "none":
            self.feature_names_out_ = cols
            return self
        y = np.asarray(y)
        k = min(self.k, len(cols))
        # The scoring methods cannot read blanks. Blanks are filled with the training median ONLY to rank
        # features here; the model itself never sees these filled values.
        X = X.fillna(X.median()).fillna(0)
        Z = StandardScaler().fit_transform(X.values)        # linear selectors need comparable scales
        methods = self.METHODS if self.method == "consensus" else [self.method]
        votes = pd.DataFrame(0, index=cols, columns=methods)
        for m in methods:
            votes.loc[list(self._nominate(m, X, Z, y, k)), m] = 1
        votes["votes"] = votes.sum(axis=1)
        self.votes_ = votes.sort_values("votes", ascending=False)
        need = self.min_votes if self.method == "consensus" else 1
        keep = set(votes.index[votes["votes"] >= need])
        if len(keep) < 3:
            keep = set(self.votes_.index[:3])
        self.feature_names_out_ = [c for c in cols if c in keep]
        return self

    def transform(self, X):
        return X[self.feature_names_out_]


def _scaler(name):
    return {"none": "passthrough", "standard": StandardScaler(), "minmax": MinMaxScaler(),
            "robust": RobustScaler()}[name]


def _numeric_imputer(name):
    if name == "none":
        return "passthrough"                     # blanks stay blank (only for algorithms in config.READS_BLANKS)
    if name == "mean":
        return SimpleImputer(strategy="mean")
    if name == "median":
        return SimpleImputer(strategy="median")
    if name == "knn":
        return StandardisedKNNImputer(n_neighbors=5)
    if name == "iterative":
        return IterativeImputer(max_iter=15, tol=1e-3, random_state=config.SEED)
    raise ValueError(name)


def make_preprocessor(cfg: PrepConfig) -> Pipeline:
    """Build the (unfitted) preprocessing Pipeline described by cfg."""
    if cfg.imputer == "none":
        sex_enc = SexKeepBlank()
    else:
        sex_enc = Pipeline([("impute", SimpleImputer(strategy="most_frequent")),
                            ("binary", OneHotEncoder(drop="if_binary", sparse_output=False, handle_unknown="ignore"))])
    ref_enc = Pipeline([("impute", SimpleImputer(strategy="most_frequent")),
                        ("onehot", OneHotEncoder(min_frequency=20, handle_unknown="infrequent_if_exist",
                                                 sparse_output=False))])
    impute_encode = ColumnTransformer(
        [("numeric", _numeric_imputer(cfg.imputer), config.NUMERIC_COLS),
         ("sex", sex_enc, ["sex"]),
         ("referral", ref_enc, ["referral_source"])],
        remainder="passthrough", verbose_feature_names_out=False).set_output(transform="pandas")
    scaler = _scaler(cfg.scaler)
    if scaler != "passthrough":
        scaler.set_output(transform="pandas")
    steps = [
        ("fti", FTIRecompute(enabled=cfg.recompute_fti)),
        ("indicators", DropColumns(columns=() if cfg.missing_indicators else tuple(config.MEASURED_COLS))),
        ("impute_encode", impute_encode),
        ("features", ClinicalFeatures(enabled=cfg.engineer)),
        ("outliers", OutlierHandler(cfg.outliers)),
        ("transform", SkewTransformer(cfg.transform)),
        ("scale", scaler),
        ("select", FeatureSelector(cfg.selection, k=cfg.n_features, min_votes=cfg.min_votes)),
    ]
    return Pipeline(steps)


def make_full_pipeline(cfg: PrepConfig, estimator) -> ImbPipeline:
    """Preprocessing -> (SMOTE, training data only) -> model. This is the object that gets saved.
    The preprocessing steps are listed flat (imblearn does not allow a nested Pipeline before a sampler);
    preprocess_part(pipe) gives them back as one transformer. SMOTE is skipped automatically at predict time."""
    if cfg.imbalance == "smote" and cfg.imputer == "none":
        cfg = cfg.with_(imputer=config.FALLBACK_IMPUTER)   # SMOTE interpolates between patients: needs complete rows
    steps = list(make_preprocessor(cfg).steps)
    if cfg.imbalance == "smote":
        steps.append(("smote", SMOTE(random_state=config.SEED)))
    steps.append(("model", estimator))
    return ImbPipeline(steps)


def preprocess_part(pipe):
    """Everything before the model (SMOTE is a no-op at transform time)."""
    return pipe[:-1]
