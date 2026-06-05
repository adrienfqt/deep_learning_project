"""
Evaluation utilities: metrics, learning curves, ROC, and comparison tables.
FOUQUET Adrien
"""
import time
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import seaborn as sns
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
    auc,
    average_precision_score,
    precision_recall_curve,
)
from sklearn.model_selection import learning_curve, StratifiedKFold

# ── Colour palette ────────────────────────────────────────────────────────────
PALETTE = {
    "ham": "#2ecc71",
    "spam": "#e74c3c",
    "train": "#3498db",
    "val": "#e67e22",
}


# ── Core metrics ──────────────────────────────────────────────────────────────

def compute_metrics(y_true, y_pred, y_scores=None) -> dict:
    """Return accuracy, precision, recall, F1, and optionally AUC-ROC."""
    metrics = {
        "accuracy": accuracy_score(y_true, y_pred),
        "precision": precision_score(y_true, y_pred, zero_division=0),
        "recall": recall_score(y_true, y_pred, zero_division=0),
        "f1": f1_score(y_true, y_pred, zero_division=0),
    }
    if y_scores is not None:
        metrics["auc"] = roc_auc_score(y_true, y_scores)
    return metrics


# ── Confusion matrix ──────────────────────────────────────────────────────────

def plot_confusion_matrix(y_true, y_pred, title: str = "Confusion Matrix", ax=None):
    cm = confusion_matrix(y_true, y_pred)
    if ax is None:
        _, ax = plt.subplots(figsize=(5, 4))
    sns.heatmap(
        cm, annot=True, fmt="d", cmap="Blues", ax=ax,
        xticklabels=["Ham", "Spam"], yticklabels=["Ham", "Spam"],
        linewidths=0.5, linecolor="white",
    )
    ax.set_title(title, fontsize=12, fontweight="bold", pad=10)
    ax.set_xlabel("Predicted", fontsize=10)
    ax.set_ylabel("Actual", fontsize=10)
    return ax


# ── ROC curve ────────────────────────────────────────────────────────────────

def plot_roc_curves(models_scores: dict, y_test, ax=None):
    """
    Plot multiple ROC curves on the same axis.
    models_scores: {model_name: y_scores}
    """
    if ax is None:
        _, ax = plt.subplots(figsize=(7, 5))
    for name, scores in models_scores.items():
        fpr, tpr, _ = roc_curve(y_test, scores)
        roc_auc = auc(fpr, tpr)
        ax.plot(fpr, tpr, lw=1.8, label=f"{name} (AUC={roc_auc:.3f})")
    ax.plot([0, 1], [0, 1], "k--", lw=1, label="Random")
    ax.set_xlim([-0.02, 1.02])
    ax.set_ylim([-0.02, 1.05])
    ax.set_xlabel("False Positive Rate")
    ax.set_ylabel("True Positive Rate")
    ax.set_title("ROC Curves", fontweight="bold")
    ax.legend(loc="lower right", fontsize=8)
    ax.grid(alpha=0.3)
    return ax


# ── Precision-Recall curve ────────────────────────────────────────────────────

def plot_precision_recall_curves(models_scores: dict, y_test, ax=None):
    if ax is None:
        _, ax = plt.subplots(figsize=(7, 5))
    for name, scores in models_scores.items():
        precision, recall, _ = precision_recall_curve(y_test, scores)
        ap = average_precision_score(y_test, scores)
        ax.plot(recall, precision, lw=1.8, label=f"{name} (AP={ap:.3f})")
    ax.set_xlabel("Recall")
    ax.set_ylabel("Precision")
    ax.set_title("Precision-Recall Curves", fontweight="bold")
    ax.legend(loc="upper right", fontsize=8)
    ax.grid(alpha=0.3)
    return ax


# ── Learning curve (bias/variance) ───────────────────────────────────────────

def plot_learning_curve(
    estimator, X_train, y_train,
    cv: int = 5, scoring: str = "f1",
    title: str = "Learning Curve", ax=None,
):
    """
    Diagnose bias/variance:
      - high train score + low val score → overfitting (high variance)
      - both scores low → underfitting (high bias)
      - gap closes as n grows → more data would help
    """
    skf = StratifiedKFold(n_splits=cv, shuffle=True, random_state=42)
    train_sizes, train_scores, val_scores = learning_curve(
        estimator, X_train, y_train,
        cv=skf, scoring=scoring, n_jobs=-1,
        train_sizes=np.linspace(0.1, 1.0, 10),
    )
    tr_mean, tr_std = train_scores.mean(1), train_scores.std(1)
    vl_mean, vl_std = val_scores.mean(1), val_scores.std(1)

    if ax is None:
        _, ax = plt.subplots(figsize=(8, 5))

    ax.plot(train_sizes, tr_mean, "o-", color=PALETTE["train"], label="Train")
    ax.fill_between(
        train_sizes, tr_mean - tr_std, tr_mean + tr_std,
        alpha=0.15, color=PALETTE["train"],
    )
    ax.plot(train_sizes, vl_mean, "o-", color=PALETTE["val"], label="Cross-val")
    ax.fill_between(
        train_sizes, vl_mean - vl_std, vl_mean + vl_std,
        alpha=0.15, color=PALETTE["val"],
    )
    ax.set_xlabel("Training set size")
    ax.set_ylabel(scoring.upper())
    ax.set_title(title, fontweight="bold")
    ax.legend()
    ax.grid(alpha=0.3)
    return ax


# ── DL training history ───────────────────────────────────────────────────────

def plot_training_history(history, figsize=(14, 5)):
    """Plot loss and AUC curves from a Keras History object."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=figsize)

    ax1.plot(history.history["loss"], color=PALETTE["train"], label="Train loss")
    ax1.plot(history.history["val_loss"], color=PALETTE["val"], label="Val loss")
    ax1.set_title("Loss", fontweight="bold")
    ax1.set_xlabel("Epoch")
    ax1.legend()
    ax1.grid(alpha=0.3)

    ax2.plot(history.history["auc"], color=PALETTE["train"], label="Train AUC")
    ax2.plot(history.history["val_auc"], color=PALETTE["val"], label="Val AUC")
    ax2.set_title("AUC", fontweight="bold")
    ax2.set_xlabel("Epoch")
    ax2.legend()
    ax2.grid(alpha=0.3)

    plt.tight_layout()
    return fig


# ── Comparison table ──────────────────────────────────────────────────────────

def build_comparison_table(results: dict) -> pd.DataFrame:
    """
    Build a formatted DataFrame from a results dict.
    results: {model_name: {accuracy, precision, recall, f1, auc, train_time}}
    """
    rows = []
    for name, m in results.items():
        rows.append({
            "Model": name,
            "Accuracy": f"{m.get('accuracy', 0):.4f}",
            "Precision": f"{m.get('precision', 0):.4f}",
            "Recall": f"{m.get('recall', 0):.4f}",
            "F1-Score": f"{m.get('f1', 0):.4f}",
            "AUC-ROC": f"{m.get('auc', 0):.4f}",
            "Train Time (s)": f"{m.get('train_time', 0):.2f}",
        })
    return pd.DataFrame(rows).set_index("Model")
