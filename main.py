
# ============================================================
# INTERACTIVE ROC-AUC VS PR-AUC SIMULATOR V1
# Customer Churn Prediction | Imbalanced Classification
# ============================================================

# STEP 1 - Import Libraries
# Purpose: Build an interactive model evaluation dashboard.

import numpy as np
import matplotlib.pyplot as plt

from matplotlib.widgets import Slider, Button
from matplotlib.gridspec import GridSpec

from sklearn.datasets import make_classification
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    roc_curve,
    roc_auc_score,
    precision_recall_curve,
    average_precision_score,
    confusion_matrix,
    accuracy_score,
    precision_score,
    recall_score,
    f1_score
)

# STEP 2 - Generate Synthetic Customer Churn Data
# Purpose: Train a binary classification model.

X, y = make_classification(
    n_samples=5000,
    n_features=12,
    n_informative=7,
    n_redundant=3,
    weights=[0.75, 0.25],
    class_sep=1.0,
    flip_y=0.05,
    random_state=42
)

# STEP 3 - Split Training and Testing Data
# Purpose: Avoid evaluating on training data.

X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=0.30,
    stratify=y,
    random_state=42
)

# STEP 4 - Train Logistic Regression
# Purpose: Produce churn probability scores.

model = LogisticRegression(max_iter=2000)
model.fit(X_train, y_train)

test_scores = model.predict_proba(X_test)[:, 1]

# STEP 5 - Prepare Positive and Negative Score Pools
# Purpose: Simulate different class prevalence levels.

positive_pool = test_scores[y_test == 1]
negative_pool = test_scores[y_test == 0]

rng = np.random.default_rng(42)

# Use a fixed simulation size.
SIMULATION_SIZE = 600

# Generate reproducible score samples.
# The model is NOT retrained when prevalence changes.
positive_samples = rng.choice(
    positive_pool,
    size=SIMULATION_SIZE,
    replace=True
)

negative_samples = rng.choice(
    negative_pool,
    size=SIMULATION_SIZE,
    replace=True
)

# STEP 6 - Create Dashboard Layout
# Purpose: Separate title, graphs, and controls.

plt.style.use("dark_background")

fig = plt.figure(figsize=(16, 10))

fig.canvas.manager.set_window_title(
    "ROC-AUC vs PR-AUC Simulator"
)

gs = GridSpec(
    2, 2,
    figure=fig,
    left=0.09,
    right=0.95,
    bottom=0.25,
    top=0.79,
    hspace=0.65,
    wspace=0.34
)

ax_roc = fig.add_subplot(gs[0, 0])
ax_pr = fig.add_subplot(gs[0, 1])
ax_cm = fig.add_subplot(gs[1, 0])
ax_metrics = fig.add_subplot(gs[1, 1])

# STEP 6.1 - Fixed Dashboard Title
# Purpose: Prevent title overlapping the graphs.

fig.text(
    0.50, 0.965,
    "INTERACTIVE ROC-AUC VS PR-AUC SIMULATOR",
    ha="center",
    va="center",
    fontsize=18,
    fontweight="bold"
)

# STEP 6.2 - Dynamic Summary Header
# Purpose: Show evaluation scores and class prevalence.

header_info = fig.text(
    0.50, 0.920,
    "",
    ha="center",
    va="center",
    fontsize=12,
    color="cyan"
)

# STEP 7 - Prepare Simulated Evaluation Dataset
# Purpose: Change class imbalance interactively.

def prepare_data(churn_rate):

    n_positive = round(
        SIMULATION_SIZE * churn_rate
    )

    n_negative = SIMULATION_SIZE - n_positive

    scores = np.concatenate([
        positive_samples[:n_positive],
        negative_samples[:n_negative]
    ])

    actual = np.concatenate([
        np.ones(n_positive, dtype=int),
        np.zeros(n_negative, dtype=int)
    ])

    return actual, scores


# STEP 8 - Live Dashboard Update
# Purpose: Recalculate curves and classification metrics.

def update_dashboard(value=None):

    threshold = float(threshold_slider.val)

    churn_rate = float(prevalence_slider.val)

    actual, scores = prepare_data(churn_rate)

    predicted = (scores >= threshold).astype(int)

    # STEP 8.1 - Confusion Matrix
    # Purpose: Count TP, TN, FP, and FN.

    tn, fp, fn, tp = confusion_matrix(
        actual,
        predicted,
        labels=[0, 1]
    ).ravel()

    # STEP 8.2 - Classification Metrics
    # Purpose: Measure performance at current threshold.

    accuracy = accuracy_score(actual, predicted)

    precision = precision_score(
        actual, predicted, zero_division=0
    )

    recall = recall_score(
        actual, predicted, zero_division=0
    )

    f1 = f1_score(
        actual, predicted, zero_division=0
    )

    tpr = recall

    fpr = fp / (fp + tn) if (fp + tn) else 0

    # STEP 8.3 - ROC-AUC
    # Purpose: Evaluate discrimination across thresholds.

    roc_fpr, roc_tpr, _ = roc_curve(
        actual, scores
    )

    roc_auc = roc_auc_score(
        actual, scores
    )

    # STEP 8.4 - Precision-Recall Curve
    # Purpose: Evaluate positive-class retrieval.

    pr_precision, pr_recall, _ = (
        precision_recall_curve(actual, scores)
    )

    # Average Precision is the reported PR summary.
    pr_ap = average_precision_score(
        actual, scores
    )

    # STEP 8.5 - ROC Curve Visualization
    # Purpose: Show FPR versus TPR.

    ax_roc.clear()

    ax_roc.plot(
        roc_fpr,
        roc_tpr,
        color="cyan",
        linewidth=2.5,
        label=f"ROC-AUC = {roc_auc:.3f}"
    )

    ax_roc.plot(
        [0, 1], [0, 1],
        "--",
        color="gray",
        label="Random Ranking"
    )

    ax_roc.scatter(
        fpr, tpr,
        color="orange",
        s=140,
        edgecolors="white",
        zorder=5,
        label=f"Threshold = {threshold:.2f}"
    )

    ax_roc.set_title(
        "ROC Curve",
        fontsize=13,
        pad=12
    )

    ax_roc.set_xlabel(
        "False Positive Rate (FPR)"
    )

    ax_roc.set_ylabel(
        "True Positive Rate (TPR)"
    )

    ax_roc.set_xlim(-0.02, 1.02)
    ax_roc.set_ylim(-0.02, 1.05)

    ax_roc.grid(alpha=0.20)

    ax_roc.legend(
        loc="lower right",
        fontsize=8
    )

    # STEP 8.6 - Precision-Recall Curve
    # Purpose: Show Precision versus Recall.

    ax_pr.clear()

    ax_pr.plot(
        pr_recall,
        pr_precision,
        color="lime",
        linewidth=2.5,
        label=f"Average Precision = {pr_ap:.3f}"
    )

    ax_pr.axhline(
        y=churn_rate,
        color="gray",
        linestyle="--",
        label=f"Baseline = {churn_rate:.0%}"
    )

    ax_pr.scatter(
        recall,
        precision,
        color="orange",
        s=140,
        edgecolors="white",
        zorder=5,
        label=f"Threshold = {threshold:.2f}"
    )

    ax_pr.set_title(
        "Precision-Recall Curve",
        fontsize=13,
        pad=12
    )

    ax_pr.set_xlabel("Recall (TPR)")
    ax_pr.set_ylabel("Precision")

    ax_pr.set_xlim(-0.02, 1.02)
    ax_pr.set_ylim(-0.02, 1.05)

    ax_pr.grid(alpha=0.20)

    ax_pr.legend(
        loc="lower left",
        fontsize=8
    )

    # STEP 8.7 - Live Confusion Matrix
    # Purpose: Display classification errors.

    ax_cm.clear()

    cm = np.array([
        [tn, fp],
        [fn, tp]
    ])

    ax_cm.imshow(
        cm,
        cmap="Blues",
        vmin=0,
        vmax=max(1, cm.max())
    )

    ax_cm.set_title(
        f"Live Confusion Matrix (N={len(actual)})",
        fontsize=13,
        pad=12
    )

    ax_cm.set_xticks([0, 1])
    ax_cm.set_yticks([0, 1])

    ax_cm.set_xticklabels([
        "No Churn", "Churn"
    ])

    ax_cm.set_yticklabels([
        "No Churn", "Churn"
    ])

    ax_cm.set_xlabel("Predicted Class")
    ax_cm.set_ylabel("Actual Class")

    labels = [
        [f"TN\n{tn}", f"FP\n{fp}"],
        [f"FN\n{fn}", f"TP\n{tp}"]
    ]

    for i in range(2):
        for j in range(2):

            ax_cm.text(
                j, i,
                labels[i][j],
                ha="center",
                va="center",
                fontsize=16,
                fontweight="bold",
                color=(
                    "white"
                    if cm[i, j] > cm.max() / 2
                    else "black"
                )
            )

    # STEP 8.8 - Live Classification Metrics
    # Purpose: Compare threshold-dependent metrics.

    ax_metrics.clear()

    metric_names = [
        "Accuracy",
        "Precision",
        "Recall/TPR",
        "F1",
        "FPR"
    ]

    metric_values = [
        accuracy,
        precision,
        recall,
        f1,
        fpr
    ]

    colors = [
        "steelblue",
        "mediumseagreen",
        "orange",
        "violet",
        "tomato"
    ]

    bars = ax_metrics.bar(
        metric_names,
        metric_values,
        color=colors,
        width=0.65
    )

    ax_metrics.set_title(
        "Live Classification Metrics",
        fontsize=13,
        pad=12
    )

    ax_metrics.set_ylabel("Metric Score")
    ax_metrics.set_ylim(0, 1.15)

    ax_metrics.tick_params(
        axis="x",
        labelsize=9
    )

    for bar, score in zip(bars, metric_values):

        ax_metrics.text(
            bar.get_x() + bar.get_width() / 2,
            score + 0.025,
            f"{score:.3f}",
            ha="center",
            fontsize=9,
            fontweight="bold"
        )

    ax_metrics.grid(
        axis="y",
        alpha=0.20
    )

    # STEP 8.9 - Update Dashboard Summary
    # Purpose: Compare ROC-AUC and AP in real time.

    header_info.set_text(
        f"ROC-AUC: {roc_auc:.3f}     |     "
        f"PR Average Precision: {pr_ap:.3f}     |     "
        f"Churn Rate: {churn_rate:.0%}"
    )

    fig.canvas.draw_idle()


# STEP 9 - Threshold Slider
# Purpose: Change the classification cutoff.

threshold_axis = fig.add_axes([
    0.22, 0.165, 0.52, 0.025
])

threshold_slider = Slider(
    ax=threshold_axis,
    label="Threshold",
    valmin=0.0,
    valmax=1.0,
    valinit=0.50,
    valstep=0.01,
    color="deepskyblue"
)

# STEP 10 - Class Imbalance Slider
# Purpose: Change percentage of actual churners.

prevalence_axis = fig.add_axes([
    0.22, 0.105, 0.52, 0.025
])

prevalence_slider = Slider(
    ax=prevalence_axis,
    label="Churn Rate",
    valmin=0.05,
    valmax=0.50,
    valinit=0.25,
    valstep=0.05,
    color="mediumseagreen"
)

# STEP 11 - Connect Interactive Controls
# Purpose: Update dashboard when sliders move.

threshold_slider.on_changed(update_dashboard)
prevalence_slider.on_changed(update_dashboard)

# STEP 12 - Reset Button
# Purpose: Restore initial slider settings.

reset_axis = fig.add_axes([
    0.83, 0.105, 0.10, 0.065
])

reset_button = Button(
    reset_axis,
    "RESET",
    color="dimgray",
    hovercolor="gray"
)

def reset_dashboard(event):
    threshold_slider.reset()
    prevalence_slider.reset()

reset_button.on_clicked(reset_dashboard)

# STEP 13 - Add Instructions
# Purpose: Guide the user through the simulation.

fig.text(
    0.50, 0.045,
    "Adjust Threshold to move the orange points. "
    "Adjust Churn Rate to explore class imbalance.",
    ha="center",
    fontsize=10,
    color="lightgray"
)

# STEP 14 - Launch Simulator
# Purpose: Open the interactive dashboard.

update_dashboard()

print("=" * 60)
print("ROC-AUC VS PR-AUC INTERACTIVE SIMULATOR")
print("=" * 60)
print("Training dataset:", len(y_train))
print("Original test dataset:", len(y_test))
print("Simulation customers:", SIMULATION_SIZE)
print("Default threshold: 0.50")
print("Default churn rate: 25%")
print("PR summary metric: Average Precision")
print("=" * 60)

plt.show()
