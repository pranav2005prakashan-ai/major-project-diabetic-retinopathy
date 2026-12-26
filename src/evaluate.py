"""
evaluate.py
-----------
Comprehensive evaluation metrics for the DR Detection model.
Computes: Accuracy, Quadratic Weighted Kappa, AUC-ROC, Confusion Matrix,
per-class Precision/Recall/F1, and generates all plots.
"""

import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import tensorflow as tf

from sklearn.metrics import (
    confusion_matrix,
    classification_report,
    roc_auc_score,
    cohen_kappa_score,
    accuracy_score
)
from sklearn.preprocessing import label_binarize
from tensorflow.keras.utils import to_categorical

# ─────────────────────────────────────────────
# DR Grade Labels
# ─────────────────────────────────────────────
CLASS_NAMES = [
    "No DR (0)",
    "Mild (1)",
    "Moderate (2)",
    "Severe (3)",
    "Proliferative DR (4)"
]


# ─────────────────────────────────────────────
# Main Evaluation Function
# ─────────────────────────────────────────────
def evaluate_model(
    model: tf.keras.Model,
    X_test: np.ndarray,
    y_test: np.ndarray,
    save_dir: str = "models"
) -> dict:
    """
    Run full evaluation on test set and generate all metrics and plots.

    Parameters
    ----------
    model    : Trained Keras model
    X_test   : Test images (N x H x W x 3), float32 in [0,1]
    y_test   : True labels (N,) integer class indices
    save_dir : Directory to save plots

    Returns
    -------
    dict with keys: accuracy, kappa, auc_roc, per_class_report
    """
    os.makedirs(save_dir, exist_ok=True)

    # ── Predictions ─────────────────────────────────────────
    print("[EVAL] Running predictions...")
    y_pred_prob = model.predict(X_test, verbose=1)      # (N, 5) probabilities
    y_pred = np.argmax(y_pred_prob, axis=1)             # (N,) class indices

    # ── Core Metrics ────────────────────────────────────────
    acc = accuracy_score(y_test, y_pred)
    kappa = cohen_kappa_score(y_test, y_pred, weights="quadratic")

    # Multi-class AUC (one-vs-rest)
    y_test_bin = label_binarize(y_test, classes=[0, 1, 2, 3, 4])
    auc = roc_auc_score(y_test_bin, y_pred_prob, multi_class="ovr", average="macro")

    print("\n" + "=" * 50)
    print("       EVALUATION RESULTS")
    print("=" * 50)
    print(f"  Accuracy               : {acc:.4f} ({acc*100:.2f}%)")
    print(f"  Quadratic Weighted Kappa: {kappa:.4f}")
    print(f"  Macro AUC-ROC          : {auc:.4f}")
    print("=" * 50)

    # Per-class report
    report = classification_report(
        y_test, y_pred,
        target_names=CLASS_NAMES,
        digits=4
    )
    print("\nClassification Report:\n")
    print(report)

    # ── Confusion Matrix ─────────────────────────────────────
    plot_confusion_matrix(y_test, y_pred, save_dir)

    # ── ROC Curves ───────────────────────────────────────────
    plot_roc_curves(y_test_bin, y_pred_prob, save_dir)

    # ── Per-class Bar Chart ──────────────────────────────────
    plot_per_class_metrics(y_test, y_pred, save_dir)

    return {
        "accuracy": acc,
        "kappa": kappa,
        "auc_roc": auc,
        "per_class_report": report
    }


# ─────────────────────────────────────────────
# Confusion Matrix Plot
# ─────────────────────────────────────────────
def plot_confusion_matrix(y_true: np.ndarray, y_pred: np.ndarray, save_dir: str):
    """Plot normalized and raw confusion matrix side-by-side."""
    cm = confusion_matrix(y_true, y_pred)
    cm_norm = cm.astype("float") / cm.sum(axis=1, keepdims=True)

    fig, axes = plt.subplots(1, 2, figsize=(16, 6))

    short_names = ["No DR", "Mild", "Moderate", "Severe", "Prolif."]

    for ax, data, title, fmt in zip(
        axes,
        [cm, cm_norm],
        ["Confusion Matrix (Raw)", "Confusion Matrix (Normalized)"],
        ["d", ".2f"]
    ):
        sns.heatmap(
            data, annot=True, fmt=fmt, cmap="Blues",
            xticklabels=short_names, yticklabels=short_names,
            linewidths=0.5, ax=ax, cbar=True
        )
        ax.set_title(title, fontsize=13, fontweight="bold")
        ax.set_xlabel("Predicted Label", fontsize=11)
        ax.set_ylabel("True Label", fontsize=11)

    plt.tight_layout()
    path = os.path.join(save_dir, "confusion_matrix.png")
    plt.savefig(path, dpi=150)
    print(f"[PLOT] Confusion matrix saved to {path}")
    plt.show()


# ─────────────────────────────────────────────
# ROC Curves Plot
# ─────────────────────────────────────────────
def plot_roc_curves(y_test_bin: np.ndarray, y_pred_prob: np.ndarray, save_dir: str):
    """Plot per-class ROC curves with AUC scores."""
    from sklearn.metrics import roc_curve, auc

    colors = ["#1f77b4", "#ff7f0e", "#2ca02c", "#d62728", "#9467bd"]
    short_names = ["No DR", "Mild", "Moderate", "Severe", "Proliferative DR"]

    plt.figure(figsize=(10, 8))

    for i, (name, color) in enumerate(zip(short_names, colors)):
        fpr, tpr, _ = roc_curve(y_test_bin[:, i], y_pred_prob[:, i])
        roc_auc = auc(fpr, tpr)
        plt.plot(fpr, tpr, color=color, lw=2, label=f"{name} (AUC = {roc_auc:.3f})")

    plt.plot([0, 1], [0, 1], "k--", lw=1.5, label="Random Classifier")
    plt.xlim([0.0, 1.0])
    plt.ylim([0.0, 1.05])
    plt.xlabel("False Positive Rate", fontsize=12)
    plt.ylabel("True Positive Rate", fontsize=12)
    plt.title("ROC Curves — DR Classification (One-vs-Rest)", fontsize=14, fontweight="bold")
    plt.legend(loc="lower right", fontsize=10)
    plt.grid(True, alpha=0.3)

    path = os.path.join(save_dir, "roc_curves.png")
    plt.savefig(path, dpi=150)
    print(f"[PLOT] ROC curves saved to {path}")
    plt.show()


# ─────────────────────────────────────────────
# Per-Class Precision / Recall / F1 Bar Chart
# ─────────────────────────────────────────────
def plot_per_class_metrics(y_true: np.ndarray, y_pred: np.ndarray, save_dir: str):
    """Bar chart of per-class Precision, Recall, and F1-Score."""
    from sklearn.metrics import precision_recall_fscore_support

    precision, recall, f1, _ = precision_recall_fscore_support(
        y_true, y_pred, labels=[0, 1, 2, 3, 4], zero_division=0
    )

    short_names = ["No DR", "Mild", "Moderate", "Severe", "Proliferative"]
    x = np.arange(len(short_names))
    width = 0.25

    fig, ax = plt.subplots(figsize=(12, 6))
    bars1 = ax.bar(x - width, precision, width, label="Precision", color="#1f77b4", alpha=0.85)
    bars2 = ax.bar(x,         recall,    width, label="Recall",    color="#ff7f0e", alpha=0.85)
    bars3 = ax.bar(x + width, f1,        width, label="F1-Score",  color="#2ca02c", alpha=0.85)

    ax.set_xlabel("DR Grade", fontsize=12)
    ax.set_ylabel("Score", fontsize=12)
    ax.set_title("Per-Class Precision, Recall & F1-Score", fontsize=14, fontweight="bold")
    ax.set_xticks(x)
    ax.set_xticklabels(short_names)
    ax.set_ylim(0, 1.15)
    ax.legend(fontsize=11)
    ax.grid(True, axis="y", alpha=0.3)

    # Add value labels on bars
    for bars in [bars1, bars2, bars3]:
        for bar in bars:
            h = bar.get_height()
            ax.text(
                bar.get_x() + bar.get_width() / 2., h + 0.01,
                f"{h:.2f}", ha="center", va="bottom", fontsize=8
            )

    plt.tight_layout()
    path = os.path.join(save_dir, "per_class_metrics.png")
    plt.savefig(path, dpi=150)
    print(f"[PLOT] Per-class metrics saved to {path}")
    plt.show()


# ─────────────────────────────────────────────
# Compare Multiple Models
# ─────────────────────────────────────────────
def compare_models(results: dict, save_dir: str = "models"):
    """
    Create a comparison table and bar chart for multiple trained models.

    Parameters
    ----------
    results : { model_name: {"accuracy": float, "kappa": float, "auc_roc": float} }
    save_dir: Directory to save the comparison chart
    """
    df = pd.DataFrame(results).T
    df.index.name = "Model"
    df.columns = ["Accuracy", "Quadratic Kappa", "AUC-ROC"]
    print("\nModel Comparison:\n")
    print(df.to_string())

    ax = df.plot(kind="bar", figsize=(10, 6), colormap="Set2", edgecolor="black")
    ax.set_title("Transfer Learning Model Comparison", fontsize=14, fontweight="bold")
    ax.set_xlabel("Model")
    ax.set_ylabel("Score")
    ax.set_ylim(0, 1.1)
    ax.legend(loc="lower right")
    plt.xticks(rotation=0)
    plt.tight_layout()

    path = os.path.join(save_dir, "model_comparison.png")
    plt.savefig(path, dpi=150)
    print(f"[PLOT] Model comparison chart saved to {path}")
    plt.show()
    return df


if __name__ == "__main__":
    print("[TEST] Evaluate module loaded successfully.")
