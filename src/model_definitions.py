"""
model_definitions.py - the ten algorithms, their baseline settings and their Optuna search spaces.

Each algorithm is described once by a ModelSpec:
  * build(params, n_classes, balance) -> a fresh, unfitted estimator
  * needs_scaling   -> which preprocessing profile it uses (distance/margin/linear models need scaling)
  * space(trial)    -> the hyper-parameters Optuna may tune, with algorithm-appropriate ranges
  * how_it_works    -> a one-paragraph explanation used in the docs and the app

Different hyper-parameter settings of one algorithm are NOT counted as different algorithms,
and the same algorithm used in Stage 1 and Stage 2 is still one algorithm: there are exactly 10.
"""
import inspect
from dataclasses import dataclass
from typing import Callable

import numpy as np
from lightgbm import LGBMClassifier
from sklearn.base import BaseEstimator, ClassifierMixin, clone
from sklearn.ensemble import AdaBoostClassifier, ExtraTreesClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import GaussianNB
from sklearn.neighbors import KNeighborsClassifier
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier
from sklearn.utils.class_weight import compute_sample_weight
from xgboost import XGBClassifier

import config

SEED = config.SEED


class BalancedSampleWeights(ClassifierMixin, BaseEstimator):
    """Class weighting for estimators that accept sample_weight but have no class_weight option
    (XGBoost, Gaussian NB, AdaBoost): each class gets the same total weight during training."""

    def __init__(self, estimator=None):
        self.estimator = estimator

    def fit(self, X, y):
        self.estimator_ = clone(self.estimator).fit(X, y, sample_weight=compute_sample_weight("balanced", y))
        self.classes_ = self.estimator_.classes_
        return self

    def predict(self, X):
        return self.estimator_.predict(X)

    def predict_proba(self, X):
        return self.estimator_.predict_proba(X)

    @property
    def feature_importances_(self):
        return self.estimator_.feature_importances_


def apply_class_balance(est, balance: bool):
    """Return (estimator, how) - how the 'class weights' option was implemented for this algorithm."""
    if not balance:
        return est, "none"
    if "class_weight" in est.get_params():
        return est.set_params(class_weight="balanced"), "class_weight='balanced'"
    if "sample_weight" in inspect.signature(est.fit).parameters:
        return BalancedSampleWeights(est), "balanced sample_weight"
    return est, "not supported (KNN has no training-time weights)"


def unwrap(model):
    """The underlying scikit-learn/XGBoost/LightGBM estimator inside our wrapper (for SHAP / importances)."""
    return model.estimator_ if isinstance(model, BalancedSampleWeights) else model


# ============================================================================= builders
def _lr(p, n_classes):
    p = dict(p)
    solver = p.pop("solver", "lbfgs")
    l1 = p.pop("l1_ratio", 0.0) if solver in ("saga", "liblinear") else 0.0
    if solver == "liblinear" and n_classes > 2:
        solver = "saga"                      # liblinear is binary-only in scikit-learn 1.9
    return LogisticRegression(solver=solver, l1_ratio=l1, max_iter=5000, random_state=SEED, **p)


def _dt(p, n_classes):
    return DecisionTreeClassifier(random_state=SEED, **p)


def _rf(p, n_classes):
    return RandomForestClassifier(random_state=SEED, n_jobs=config.N_JOBS, **p)


def _et(p, n_classes):
    return ExtraTreesClassifier(random_state=SEED, n_jobs=config.N_JOBS, **p)


def _knn(p, n_classes):
    p = dict(p)
    metric = p.pop("metric", "euclidean")
    return KNeighborsClassifier(metric=metric, n_jobs=config.N_JOBS, **p)


def _svm(p, n_classes):
    p = dict(p)
    if p.get("kernel") == "linear":
        p.pop("gamma", None)
    # No probability=True (deprecated in scikit-learn 1.9): ranking metrics use decision_function,
    # Stage-1 calibration is done separately, and Stage-2 probabilities (app only) come from
    # CalibratedClassifierCV in model_training.fit_final.
    return SVC(cache_size=500, random_state=SEED, **p)


def _gnb(p, n_classes):
    return GaussianNB(**p)


def _ada(p, n_classes):
    p = dict(p)
    depth = p.pop("base_depth", 1)
    return AdaBoostClassifier(estimator=DecisionTreeClassifier(max_depth=depth, random_state=SEED),
                              random_state=SEED, **p)


def _xgb(p, n_classes):
    return XGBClassifier(random_state=SEED, n_jobs=config.N_JOBS, verbosity=0, tree_method="hist", **p)


def _lgbm(p, n_classes):
    p = dict(p)
    if "subsample" in p:
        p.setdefault("subsample_freq", 1)    # bagging_fraction only works with a bagging frequency
    return LGBMClassifier(random_state=SEED, n_jobs=config.N_JOBS, verbose=-1, **p)


# ============================================================================= Optuna search spaces
def _space_lr(t):
    solver = t.suggest_categorical("solver", ["lbfgs", "newton-cg", "saga", "liblinear"])
    p = {"C": t.suggest_float("C", 1e-3, 100, log=True), "solver": solver}
    if solver in ("saga", "liblinear"):
        p["l1_ratio"] = t.suggest_categorical("l1_ratio", [0.0, 1.0])     # L2 (ridge) or L1 (lasso)
    return p


def _space_dt(t):
    return {"max_depth": t.suggest_int("max_depth", 2, 20),
            "min_samples_split": t.suggest_int("min_samples_split", 2, 60),
            "min_samples_leaf": t.suggest_int("min_samples_leaf", 1, 30),
            "ccp_alpha": t.suggest_float("ccp_alpha", 1e-6, 1e-2, log=True),       # cost-complexity pruning
            "criterion": t.suggest_categorical("criterion", ["gini", "entropy"])}


def _space_rf(t):
    return {"n_estimators": t.suggest_int("n_estimators", 100, 600, step=50),
            "max_depth": t.suggest_categorical("max_depth", [None, 6, 10, 16, 24]),
            "max_features": t.suggest_categorical("max_features", ["sqrt", "log2", 0.5, 0.8]),
            "min_samples_leaf": t.suggest_int("min_samples_leaf", 1, 10)}


def _space_et(t):
    return {"n_estimators": t.suggest_int("n_estimators", 100, 600, step=50),
            "max_features": t.suggest_categorical("max_features", ["sqrt", "log2", 0.5, 0.8, 1.0]),
            "min_samples_leaf": t.suggest_int("min_samples_leaf", 1, 10),
            "max_depth": t.suggest_categorical("max_depth", [None, 10, 20])}


def _space_knn(t):
    return {"n_neighbors": t.suggest_int("n_neighbors", 1, 75, log=True),
            "weights": t.suggest_categorical("weights", ["uniform", "distance"]),
            "metric": t.suggest_categorical("metric", ["euclidean", "manhattan", "chebyshev"])}


def _space_svm(t):
    kernel = t.suggest_categorical("kernel", ["linear", "rbf"])
    p = {"kernel": kernel, "C": t.suggest_float("C", 1e-2, 30, log=True)}
    if kernel == "rbf":
        p["gamma"] = t.suggest_float("gamma", 1e-4, 1.0, log=True)
    return p


def _space_gnb(t):
    return {"var_smoothing": t.suggest_float("var_smoothing", 1e-12, 1e-1, log=True)}


def _space_ada(t):
    return {"n_estimators": t.suggest_int("n_estimators", 50, 500, step=50),
            "learning_rate": t.suggest_float("learning_rate", 0.01, 2.0, log=True),
            "base_depth": t.suggest_int("base_depth", 1, 4)}


def _space_xgb(t):
    return {"n_estimators": t.suggest_int("n_estimators", 100, 800, step=50),
            "learning_rate": t.suggest_float("learning_rate", 0.01, 0.3, log=True),
            "max_depth": t.suggest_int("max_depth", 2, 9),
            "subsample": t.suggest_float("subsample", 0.6, 1.0),
            "colsample_bytree": t.suggest_float("colsample_bytree", 0.5, 1.0),
            "min_child_weight": t.suggest_float("min_child_weight", 0.5, 10, log=True),
            "reg_lambda": t.suggest_float("reg_lambda", 1e-3, 20, log=True),
            "reg_alpha": t.suggest_float("reg_alpha", 1e-4, 5, log=True)}


def _space_lgbm(t):
    return {"n_estimators": t.suggest_int("n_estimators", 100, 800, step=50),
            "learning_rate": t.suggest_float("learning_rate", 0.01, 0.3, log=True),
            "num_leaves": t.suggest_int("num_leaves", 4, 96, log=True),
            "colsample_bytree": t.suggest_float("colsample_bytree", 0.5, 1.0),   # = feature_fraction
            "subsample": t.suggest_float("subsample", 0.5, 1.0),                 # = bagging_fraction
            "min_child_samples": t.suggest_int("min_child_samples", 5, 100, log=True),
            "reg_lambda": t.suggest_float("reg_lambda", 1e-3, 20, log=True)}


@dataclass(frozen=True)
class ModelSpec:
    key: str
    name: str
    family: str
    needs_scaling: bool
    builder: Callable
    baseline: dict
    space: Callable
    tree_based: bool
    how_it_works: str

    def build(self, params=None, n_classes=2, balance=False):
        params = {**self.baseline, **(params or {})}
        est, _ = apply_class_balance(self.builder(params, n_classes), balance)
        return est

    def balance_method(self, n_classes=2):
        return apply_class_balance(self.builder(self.baseline, n_classes), True)[1]


SPECS = {s.key: s for s in [
    ModelSpec("logistic_regression", "Logistic Regression", "linear", True, _lr, {"C": 1.0, "solver": "lbfgs"},
              _space_lr, False,
              "Learns one weight per feature and passes the weighted sum through the sigmoid (softmax for "
              "several classes) to get a probability. The decision boundary is a straight line (hyperplane) in "
              "feature space; C controls regularisation (small C = strong penalty on large weights)."),
    ModelSpec("decision_tree", "Decision Tree", "tree", False, _dt, {"max_depth": 8, "min_samples_leaf": 5},
              _space_dt, True,
              "Asks a sequence of yes/no questions (e.g. 'TSH > 6.1?') chosen to make each branch as pure as "
              "possible (Gini or entropy). Depth, minimum samples per split/leaf and cost-complexity pruning "
              "(ccp_alpha) stop it from memorising the training data."),
    ModelSpec("random_forest", "Random Forest", "tree", False, _rf, {"n_estimators": 300},
              _space_rf, True,
              "Bagging: many deep trees, each trained on a bootstrap sample of patients and allowed to look at a "
              "random subset of features at every split (max_features). Averaging their votes cancels much of the "
              "individual trees' variance."),
    ModelSpec("extra_trees", "Extra Trees", "tree", False, _et, {"n_estimators": 300},
              _space_et, True,
              "Like a random forest, but each split threshold is drawn at random instead of searched for the best "
              "one, and by default every tree sees all patients. The extra randomness lowers variance further and "
              "trains faster."),
    ModelSpec("knn", "K-Nearest Neighbors", "distance", True, _knn, {"n_neighbors": 15, "weights": "distance"},
              _space_knn, False,
              "No training phase: a new patient gets the majority class of the K most similar training patients, "
              "measured by a distance metric (Euclidean, Manhattan, Chebyshev). Features must be scaled, "
              "otherwise the largest-valued lab dominates the distance."),
    ModelSpec("svm", "Support Vector Machine", "margin", True, _svm, {"kernel": "rbf", "C": 1.0, "gamma": "scale"},
              _space_svm, False,
              "Finds the boundary with the widest margin between the classes. The RBF kernel lets that boundary "
              "curve; C trades margin width against training errors and gamma sets how local the curvature is. "
              "Scores are distances to the boundary, not probabilities."),
    # Gaussian NB does not need scaling, but it assumes bell-shaped features, so it shares the
    # "scaled" preprocessing profile where skew transforms are tested (scaling itself is harmless for it).
    ModelSpec("gaussian_nb", "Gaussian Naive Bayes", "probabilistic", True, _gnb, {"var_smoothing": 1e-9},
              _space_gnb, False,
              "Applies Bayes' theorem P(class | x) ∝ P(class) · Π P(x_i | class), assuming every feature is "
              "independent of the others given the class and normally distributed within each class. Very fast; "
              "the independence assumption is clearly violated here (FTI = TT4 / T4U)."),
    ModelSpec("adaboost", "AdaBoost", "boosting", False, _ada,
              {"n_estimators": 200, "learning_rate": 0.5, "base_depth": 1},
              _space_ada, True,
              "Boosting: trains small trees one after another; after each tree, the patients it got wrong receive "
              "more weight so the next tree concentrates on them. The final vote weights each tree by its accuracy."),
    ModelSpec("xgboost", "XGBoost", "boosting", False, _xgb,
              {"n_estimators": 300, "max_depth": 4, "learning_rate": 0.05},
              _space_xgb, True,
              "Gradient boosting: each new tree is fitted to the remaining errors (gradients of the loss) of the "
              "trees so far, with L1/L2 regularisation of leaf weights, row subsampling and column subsampling "
              "to control overfitting."),
    ModelSpec("lightgbm", "LightGBM", "boosting", False, _lgbm,
              {"n_estimators": 300, "learning_rate": 0.05, "num_leaves": 15},
              _space_lgbm, True,
              "Gradient boosting that grows trees leaf-wise (always splitting the leaf with the biggest gain) and "
              "bins feature values into histograms, which makes it very fast. num_leaves, min_child_samples and "
              "feature/bagging fractions keep its flexibility in check."),
]}

assert list(SPECS) == config.ALGORITHMS, "the 10 algorithms in config and model_definitions must match"


def scores_for(model, X):
    """Continuous scores for ranking metrics: probabilities if available, otherwise decision_function."""
    if hasattr(model, "predict_proba"):
        try:
            return np.asarray(model.predict_proba(X)), True
        except AttributeError:
            pass                                   # SVC(probability=False) exposes predict_proba but raises
    return np.asarray(model.decision_function(X)), False
