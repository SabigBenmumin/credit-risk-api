
from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.metrics import (
    confusion_matrix,
    precision_score,
    recall_score,
    f1_score,
    accuracy_score,
    precision_recall_curve,
)


# ==================================================
# 1. Configuration
# ==================================================

MODEL_DIR = Path("models")
OUTPUT_DIR = Path("outputs/plots")

VERSION = 1

THRESHOLD = 0.50

THRESHOLDS = np.linspace(0.05, 0.95, 91)

MODELS = {
    "Logistic Regression":
        MODEL_DIR / f"eval_logisticregression_v{VERSION}.npz",

    "Hist Gradient Boosting":
        MODEL_DIR / f"eval_histgradientboosting_v{VERSION}.npz",
}

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

COLORS = {
    "Logistic Regression": "tab:blue",
    "Hist Gradient Boosting": "tab:orange",
}


# ==================================================
# 2. Load Evaluation Data
# ==================================================

def load_eval(path: Path):

    if not path.exists():
        raise FileNotFoundError(f"File not found: {path}")

    with np.load(path) as data:
        y_test = data["y_test"]
        y_proba = data["y_proba"]

    # Support both 1D and 2D probability arrays
    if y_proba.ndim == 2:
        y_proba = y_proba[:, 1]

    if len(y_test) != len(y_proba):
        raise ValueError(f"Data length mismatch: {path}")

    return y_test, y_proba


# ==================================================
# 3. Evaluation Function
# ==================================================

def evaluate_threshold(y_test, y_proba, threshold):

    y_pred = (y_proba >= threshold).astype(int)

    # Standard order: [0, 1]
    tn, fp, fn, tp = confusion_matrix(
        y_test,
        y_pred,
        labels=[0, 1]
    ).ravel()

    return {
        "threshold": threshold,
        "precision": precision_score(
            y_test, y_pred, zero_division=0
        ),
        "recall": recall_score(
            y_test, y_pred, zero_division=0
        ),
        "f1": f1_score(
            y_test, y_pred, zero_division=0
        ),
        "accuracy": accuracy_score(
            y_test, y_pred
        ),
        "tn": tn,
        "fp": fp,
        "fn": fn,
        "tp": tp,
    }


# ==================================================
# 4. Load Both Models
# ==================================================

results = {}

for name, path in MODELS.items():

    y_test, y_proba = load_eval(path)

    results[name] = {
        "y_test": y_test,
        "y_proba": y_proba,
    }


# Ensure both models use the same test samples
lr = results["Logistic Regression"]
hgb = results["Hist Gradient Boosting"]

if not np.array_equal(lr["y_test"], hgb["y_test"]):
    raise ValueError(
        "Models do not share the same test labels/order."
    )


# ==================================================
# 5. Calculate Metrics Across Thresholds
# ==================================================

for name, data in results.items():

    data["threshold_results"] = [
        evaluate_threshold(
            data["y_test"],
            data["y_proba"],
            threshold
        )
        for threshold in THRESHOLDS
    ]

    data["selected"] = evaluate_threshold(
        data["y_test"],
        data["y_proba"],
        THRESHOLD
    )


# ==================================================
# 6. Plot Configuration
# ==================================================

sns.set_theme(
    style="whitegrid",
    font_scale=0.85
)

fig, axes = plt.subplots(
    2, 2,
    figsize=(13, 8.5),
    layout="constrained"
)

fig.suptitle(
    "Default Payment Prediction - Model Comparison",
    fontsize=15,
    fontweight="bold"
)


# ==================================================
# 7. Confusion Matrix
# ==================================================

for ax, (name, data) in zip(
    axes[0],
    results.items()
):

    y_pred = (
        data["y_proba"] >= THRESHOLD
    ).astype(int)

    # Rows = Prediction
    # Columns = Actual
    # Order: Yes (1), No (0)
    cm = confusion_matrix(
        y_pred,
        data["y_test"],
        labels=[1, 0]
    )

    annotations = np.array([
        [f"TP\n{cm[0, 0]:,}", f"FP\n{cm[0, 1]:,}"],
        [f"FN\n{cm[1, 0]:,}", f"TN\n{cm[1, 1]:,}"],
    ])

    sns.heatmap(
        cm,
        annot=annotations,
        fmt="",
        cmap="Blues",
        cbar=False,
        square=True,
        annot_kws={"fontsize": 10},
        xticklabels=["Yes (1)", "No (0)"],
        yticklabels=["Yes (1)", "No (0)"],
        ax=ax
    )

    ax.set_title(
        f"{name} | Threshold = {THRESHOLD}",
        fontsize=10,
        pad=8
    )

    ax.set_xlabel("Actual", fontsize=9)
    ax.set_ylabel("Prediction", fontsize=9)

    ax.tick_params(
        axis="both",
        labelsize=8,
        rotation=0
    )


# ==================================================
# 8. Precision-Recall Curve
# ==================================================

ax = axes[1, 0]

for name, data in results.items():

    precision, recall, _ = precision_recall_curve(
        data["y_test"],
        data["y_proba"]
    )

    ax.plot(
        recall,
        precision,
        color=COLORS[name],
        linewidth=1.8,
        label=name
    )

    # Mark selected threshold
    selected = data["selected"]

    ax.scatter(
        selected["recall"],
        selected["precision"],
        color=COLORS[name],
        s=45,
        edgecolors="black",
        linewidths=0.5,
        zorder=5
    )

ax.set_title(
    "Precision-Recall Curve",
    fontsize=11
)

ax.set_xlabel("Recall", fontsize=9)
ax.set_ylabel("Precision", fontsize=9)

ax.set_xlim(0, 1)
ax.set_ylim(0, 1)

ax.legend(fontsize=8, loc="best")


# ==================================================
# 9. Metrics vs Threshold
# ==================================================

ax = axes[1, 1]

METRICS = {
    "precision": "-",
    "recall": "--",
    "f1": ":",
}

for name, data in results.items():

    threshold_results = data["threshold_results"]

    for metric, linestyle in METRICS.items():

        values = [
            result[metric]
            for result in threshold_results
        ]

        ax.plot(
            THRESHOLDS,
            values,
            color=COLORS[name],
            linestyle=linestyle,
            linewidth=1.5,
            label=f"{name} - {metric}"
        )

ax.axvline(
    THRESHOLD,
    color="black",
    linestyle="-.",
    linewidth=1,
    alpha=0.7,
    label=f"Threshold = {THRESHOLD}"
)

ax.set_title(
    "Metrics vs Threshold",
    fontsize=11
)

ax.set_xlabel("Threshold", fontsize=9)
ax.set_ylabel("Score", fontsize=9)

ax.set_xlim(0, 1)
ax.set_ylim(0, 1)

ax.legend(
    fontsize=7,
    loc="best",
    framealpha=0.9
)


# ==================================================
# 10. False Positive vs False Negative
# ==================================================

fig2, ax = plt.subplots(
    figsize=(9, 5),
    layout="constrained"
)

for name, data in results.items():

    threshold_results = data["threshold_results"]

    fp_values = [
        result["fp"]
        for result in threshold_results
    ]

    fn_values = [
        result["fn"]
        for result in threshold_results
    ]

    ax.plot(
        THRESHOLDS,
        fp_values,
        color=COLORS[name],
        linestyle="-",
        linewidth=1.8,
        label=f"{name} - FP"
    )

    ax.plot(
        THRESHOLDS,
        fn_values,
        color=COLORS[name],
        linestyle="--",
        linewidth=1.8,
        label=f"{name} - FN"
    )

ax.axvline(
    THRESHOLD,
    color="black",
    linestyle="-.",
    linewidth=1,
    alpha=0.7,
    label=f"Threshold = {THRESHOLD}"
)

ax.set_title(
    "False Positive vs False Negative",
    fontsize=12
)

ax.set_xlabel("Threshold", fontsize=10)
ax.set_ylabel("Number of Samples", fontsize=10)

ax.legend(
    fontsize=8,
    loc="best"
)


# ==================================================
# 11. Save Figures
# ==================================================

output_path = OUTPUT_DIR / "model_comparison.png"
error_path = OUTPUT_DIR / "error_analysis.png"

fig.savefig(
    output_path,
    dpi=150,
    bbox_inches="tight"
)

fig2.savefig(
    error_path,
    dpi=150,
    bbox_inches="tight"
)

print(f"Saved: {output_path}")
print(f"Saved: {error_path}")


# ==================================================
# 12. Print Evaluation Results
# ==================================================

print("\n========== MODEL COMPARISON ==========")

for name, data in results.items():

    print(f"\n{name}")
    print("-" * 40)

    for key, value in data["selected"].items():

        if isinstance(value, float):
            print(f"{key:12}: {value:.4f}")
        else:
            print(f"{key:12}: {value}")

plt.show()
