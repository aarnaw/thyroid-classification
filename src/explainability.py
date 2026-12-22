"""
explainability.py - SHAP explanations that match the model actually making the prediction.

SHAP splits one prediction into additive contributions per feature (Shapley values from
cooperative game theory): prediction = base value + sum of contributions.

Explainer choice:
  * tree models (Decision Tree, Random Forest, Extra Trees, XGBoost, LightGBM) -> TreeExplainer (exact, fast)
  * Logistic Regression -> LinearExplainer (exact for a linear model, on the log-odds scale)
  * everything else (AdaBoost, KNN, SVM, Gaussian NB, calibrated wrappers) -> PermutationExplainer
    with a background sample (model-agnostic approximation) on the model's decision score where it
    has one (AdaBoost, SVM), otherwise on its predicted probability (KNN, Gaussian NB)
Explanations are computed on the PREPROCESSED features that the model really receives
(after imputation, encoding and feature engineering).
"""
import numpy as np
import pandas as pd
import shap

from src.model_definitions import SPECS, scores_for, unwrap

TREE_OK = {"decision_tree", "random_forest", "extra_trees", "xgboost", "lightgbm"}


def _parts(pipe):
    from src.preprocessing import preprocess_part
    return preprocess_part(pipe), pipe.named_steps["model"]


class PipelineExplainer:
    """Explain a fitted Pipeline (preprocess -> [smote] -> model) for one output column."""

    def __init__(self, pipe, key, background: pd.DataFrame, output=1, n_background=100, seed=0):
        self.pipe, self.key, self.output = pipe, key, output
        self.pre, self.model = _parts(pipe)
        bg = self.pre.transform(background.sample(min(n_background, len(background)), random_state=seed))
        self.columns = list(bg.columns)
        inner = unwrap(self.model)
        if key in TREE_OK and not hasattr(self.model, "calibrated_classifiers_"):
            self.kind = "tree"
            self.explainer = shap.TreeExplainer(inner)
        elif key == "logistic_regression":
            self.kind = "linear"
            self.explainer = shap.LinearExplainer(inner, bg)
        else:
            self.kind = "permutation"

            # Explain the model's own decision score when it has one (AdaBoost, SVM): AdaBoost's
            # probabilities are squeezed into a narrow band, which would hide the feature effects.
            self.uses_decision = hasattr(self.model, "decision_function")

            def f(Z):
                Zdf = pd.DataFrame(Z, columns=self.columns)
                s = (np.asarray(self.model.decision_function(Zdf)) if self.uses_decision
                     else scores_for(self.model, Zdf)[0])
                return s[:, self.output] if s.ndim == 2 else s
            self.explainer = shap.PermutationExplainer(f, bg.values, max_evals=6 * len(self.columns) + 1)

    def __call__(self, X: pd.DataFrame) -> shap.Explanation:
        Z = self.pre.transform(X)
        if self.kind == "permutation":
            e = self.explainer(Z.values)
            return shap.Explanation(e.values, e.base_values, data=Z.values, feature_names=self.columns)
        e = self.explainer(Z)
        vals, base = e.values, e.base_values
        if vals.ndim == 3:                         # one set of values per class
            vals = vals[:, :, self.output]
            base = base[:, self.output] if np.ndim(base) == 2 else base
        return shap.Explanation(vals, base, data=Z.values, feature_names=self.columns)

    @property
    def scale(self):
        if self.kind == "permutation":
            return "decision score" if self.uses_decision else "predicted probability"
        return {"tree": "model output (log-odds for boosting / probability for forests)",
                "linear": "log-odds"}[self.kind]


def global_importance(expl: shap.Explanation) -> pd.Series:
    return pd.Series(np.abs(expl.values).mean(axis=0), index=expl.feature_names).sort_values(ascending=False)


def top_contributions(expl_row: shap.Explanation, n=8) -> pd.DataFrame:
    s = pd.Series(expl_row.values, index=expl_row.feature_names)
    d = pd.Series(expl_row.data, index=expl_row.feature_names)
    top = s.reindex(s.abs().sort_values(ascending=False).index[:n])
    return pd.DataFrame({"feature": top.index, "contribution": top.values, "value_after_preprocessing": d[top.index].values})


def plain_language(contrib: pd.DataFrame, positive="abnormal", negative="normal") -> list:
    """Turn the largest SHAP contributions into simple sentences."""
    lines = []
    for _, r in contrib.head(4).iterrows():
        direction = positive if r.contribution > 0 else negative
        lines.append(f"**{r.feature}** pushed the prediction towards *{direction}*.")
    return lines
