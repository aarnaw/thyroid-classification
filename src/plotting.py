"""
plotting.py - one consistent, colour-blind-safe chart style for every figure.

Palette: validated categorical slots (blue, orange, aqua) for the three abnormal
classes, a neutral grey for Normal; a single blue hue for magnitudes.
"""
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

import config  # noqa: E402

SURFACE, INK, INK2, MUTED, GRID = "#fcfcfb", "#0b0b0b", "#52514e", "#a9a8a1", "#e6e5e0"
BLUE, ORANGE, AQUA, YELLOW = "#2a78d6", "#eb6834", "#1baf7a", "#eda100"
LIGHT_BLUE = "#b7d3f6"
CLASS_COLORS = {"Normal": MUTED, "Hypothyroid": BLUE, "Hyperthyroid": ORANGE, "Other": AQUA,
                "Abnormal": ORANGE}
SEQ_CMAP = matplotlib.colors.LinearSegmentedColormap.from_list(
    "seq_blue", ["#f4f8fd", "#cde2fb", "#86b6ef", "#3987e5", "#256abf", "#184f95", "#0d366b"])
DIV_CMAP = matplotlib.colors.LinearSegmentedColormap.from_list("div", [BLUE, "#e6e5e0", ORANGE])

PRETTY = {"logistic_regression": "Logistic Regression", "decision_tree": "Decision Tree",
          "random_forest": "Random Forest", "extra_trees": "Extra Trees", "knn": "KNN", "svm": "SVM",
          "gaussian_nb": "Gaussian NB", "adaboost": "AdaBoost", "xgboost": "XGBoost", "lightgbm": "LightGBM"}


def setup():
    plt.rcParams.update({
        "figure.facecolor": SURFACE, "axes.facecolor": SURFACE, "savefig.facecolor": SURFACE,
        "axes.edgecolor": "#c9c8c2", "axes.labelcolor": INK2, "xtick.color": INK2, "ytick.color": INK2,
        "text.color": INK, "axes.spines.top": False, "axes.spines.right": False,
        "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6, "axes.axisbelow": True,
        "font.size": 10, "axes.titlesize": 11, "axes.titleweight": "bold", "legend.frameon": False,
        "figure.dpi": 100, "savefig.dpi": 140, "savefig.bbox": "tight", "lines.linewidth": 2,
    })


def save(fig, folder: str, name: str):
    path = config.FIGURES_DIR / folder
    path.mkdir(parents=True, exist_ok=True)
    fig.savefig(path / f"{name}.png")
    plt.close(fig)
    return path / f"{name}.png"


def pretty(name: str) -> str:
    return PRETTY.get(name, name)


setup()
