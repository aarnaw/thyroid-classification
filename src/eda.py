"""
eda.py - exploratory data analysis figures and tables.

Class balance is shown for the whole cleaned table (it is part of the dataset overview).
Everything that could influence a modelling choice (lab distributions, missingness by class,
outliers, correlations) is computed on the TRAINING split only, so the test set never
shapes a decision.
"""
import numpy as np
import pandas as pd
from scipy import stats

import config
from src import plotting as P


def class_distribution_figure(clean: pd.DataFrame, raw_labels: pd.Series):
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1, 2, figsize=(12, 3.2), gridspec_kw={"width_ratios": [1.2, 1]})
    raw_counts = raw_labels.value_counts().reindex(config.CLASS_NAMES + ["Treatment"]).fillna(0).astype(int)
    for ax, counts, title in [(axes[0], raw_counts, "All 9,172 raw records (before scope rule)"),
                              (axes[1], clean["target_class"].value_counts().reindex(config.CLASS_NAMES),
                               f"Modelling table: {len(clean):,} untreated patients")]:
        names = list(counts.index)[::-1]
        vals = counts.values[::-1]
        ax.barh(names, vals, color=[P.CLASS_COLORS.get(n, P.YELLOW) for n in names], height=0.6)
        for i, v in enumerate(vals):
            ax.text(v + counts.max() * 0.015, i, f"{v:,} ({v / counts.sum():.1%})", va="center", color=P.INK2, fontsize=9)
        ax.set_xlim(0, counts.max() * 1.3)
        ax.set_title(title)
        ax.grid(axis="y", visible=False)
    axes[0].set_xlabel("records")
    axes[1].set_xlabel("patients")
    fig.tight_layout()
    return P.save(fig, "eda", "01_class_distribution")


def missing_figure(train: pd.DataFrame):
    import matplotlib.pyplot as plt
    import seaborn as sns
    cols = ["age", "sex"] + config.LAB_COLS
    tbl = train.groupby("target_class")[cols].apply(lambda d: d.isna().mean() * 100).reindex(config.CLASS_NAMES)
    fig, ax = plt.subplots(figsize=(8, 2.8))
    sns.heatmap(tbl, annot=True, fmt=".0f", cmap=P.SEQ_CMAP, cbar_kws={"label": "% missing"}, ax=ax,
                linewidths=2, linecolor=P.SURFACE)
    ax.set_title("% of values missing, by class (training set)")
    ax.set_ylabel("")
    P.save(fig, "eda", "02_missing_by_class")
    # Is missingness related to the class?  chi-square test of independence
    rows = []
    for c in cols:
        ct = pd.crosstab(train[c].isna(), train["target_class"])
        if ct.shape[0] == 2:
            chi2, p, *_ = stats.chi2_contingency(ct)
            rows.append({"column": c, "pct_missing_train": round(train[c].isna().mean() * 100, 1),
                         "chi2": round(chi2, 1), "p_value": p,
                         "missingness_depends_on_class": bool(p < 0.05)})
    return pd.DataFrame(rows)


def labs_by_class_figure(train: pd.DataFrame):
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1, 5, figsize=(15, 3.4))
    for ax, lab in zip(axes, config.LAB_COLS):
        data = [train.loc[train.target_class == c, lab].dropna() for c in config.CLASS_NAMES]
        bp = ax.boxplot(data, patch_artist=True, widths=0.6, showfliers=False,
                        medianprops=dict(color=P.INK, linewidth=1.5))
        for patch, c in zip(bp["boxes"], config.CLASS_NAMES):
            patch.set_facecolor(P.CLASS_COLORS[c])
            patch.set_edgecolor(P.SURFACE)
        ax.set_xticks(range(1, 5), ["Norm", "Hypo", "Hyper", "Other"])
        ax.set_title(lab)
        if lab == "TSH":
            ax.set_yscale("log")
            ax.set_ylabel("value (log scale)")
    fig.suptitle("Lab values by class, training set (outlier points hidden)", y=1.03, fontweight="bold")
    fig.tight_layout()
    return P.save(fig, "eda", "03_labs_by_class")


def correlation_figure(train: pd.DataFrame):
    import matplotlib.pyplot as plt
    import seaborn as sns
    corr = train[config.NUMERIC_COLS].corr(method="spearman")
    fig, ax = plt.subplots(figsize=(5.2, 4.2))
    sns.heatmap(corr, annot=True, fmt=".2f", cmap=P.DIV_CMAP, vmin=-1, vmax=1, ax=ax, linewidths=2,
                linecolor=P.SURFACE, cbar_kws={"label": "Spearman correlation"})
    ax.set_title("Correlation between numeric columns (train)")
    P.save(fig, "eda", "04_correlation")
    return corr


def skew_table(train: pd.DataFrame) -> pd.DataFrame:
    x = train[config.NUMERIC_COLS]
    return pd.DataFrame({"skewness": x.skew().round(2), "min": x.min(), "median": x.median(), "max": x.max()})


def outlier_table(train: pd.DataFrame) -> pd.DataFrame:
    """IQR rule on the training set: who are the 'outliers'?"""
    abnormal = train["target_class"] != "Normal"
    rows = []
    for lab in config.LAB_COLS:
        v = train[lab]
        q1, q3 = v.quantile([0.25, 0.75])
        iqr = q3 - q1
        out = (v < q1 - 1.5 * iqr) | (v > q3 + 1.5 * iqr)
        rows.append({"lab": lab, "lower_fence": round(q1 - 1.5 * iqr, 3), "upper_fence": round(q3 + 1.5 * iqr, 3),
                     "n_outliers": int(out.sum()), "pct_rows": round(out.mean() * 100, 1),
                     "pct_abnormal_among_outliers": round(abnormal[out].mean() * 100, 1) if out.any() else np.nan,
                     "pct_abnormal_overall": round(abnormal.mean() * 100, 1)})
    return pd.DataFrame(rows)


def dataset_overview(raw: pd.DataFrame, clean: pd.DataFrame) -> pd.DataFrame:
    return pd.DataFrame({
        "item": ["raw records", "raw columns", "modelling patients", "model input columns (before preprocessing)",
                 "numerical inputs", "categorical inputs", "boolean inputs",
                 "patients with no lab test at all", "visit dates (from patient_id)"],
        "value": [len(raw), raw.shape[1], len(clean), len(config.FEATURE_COLS), len(config.NUMERIC_COLS),
                  len(config.CATEGORICAL_COLS), len(config.BOOLEAN_COLS),
                  int(clean[config.LAB_COLS].isna().all(axis=1).sum()),
                  f"{clean.patient_id.str[:6].min()} to {clean.patient_id.str[:6].max()} (YYMMDD)"]})
