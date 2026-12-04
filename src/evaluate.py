"""
Evaluation metrics and visualization utilities for the multi-task
Road Sign Occlusion Detection CNN.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List, Sequence, Tuple

import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)


def evaluate_multitask_model(
    model: Any,
    x_test: np.ndarray,
    y_test_class: np.ndarray,
    y_test_occ: np.ndarray,
    occ_threshold: float = 0.5,
) -> Dict[str, Any]:
    """Evaluate both classification and occlusion heads on the test set."""
    preds = model.predict(x_test, batch_size=64, verbose=0)
    if isinstance(preds, dict):
        class_probs = preds["sign_class"]
        occ_probs = preds["occlusion"].ravel()
    else:
        class_probs, occ_probs = preds[0], preds[1].ravel()

    y_pred_class = np.argmax(class_probs, axis=1)
    y_pred_occ = (occ_probs >= occ_threshold).astype(np.int32)

    # Traffic sign classification metrics
    cls_acc = float(accuracy_score(y_test_class, y_pred_class))
    cls_prec_w = float(precision_score(y_test_class, y_pred_class, average="weighted", zero_division=0))
    cls_rec_w = float(recall_score(y_test_class, y_pred_class, average="weighted", zero_division=0))
    cls_f1_w = float(f1_score(y_test_class, y_pred_class, average="weighted", zero_division=0))
    cls_prec_m = float(precision_score(y_test_class, y_pred_class, average="macro", zero_division=0))
    cls_rec_m = float(recall_score(y_test_class, y_pred_class, average="macro", zero_division=0))
    cls_f1_m = float(f1_score(y_test_class, y_pred_class, average="macro", zero_division=0))
    cls_cm = confusion_matrix(y_test_class, y_pred_class)
    cls_report = classification_report(y_test_class, y_pred_class, zero_division=0)

    # Occlusion detection metrics
    occ_acc = float(accuracy_score(y_test_occ, y_pred_occ))
    occ_prec = float(precision_score(y_test_occ, y_pred_occ, zero_division=0))
    occ_rec = float(recall_score(y_test_occ, y_pred_occ, zero_division=0))
    occ_f1 = float(f1_score(y_test_occ, y_pred_occ, zero_division=0))
    occ_cm = confusion_matrix(y_test_occ, y_pred_occ)
    occ_roc_auc = float(roc_auc_score(y_test_occ, occ_probs))
    occ_ap = float(average_precision_score(y_test_occ, occ_probs))

    fpr, tpr, _ = roc_curve(y_test_occ, occ_probs)
    pr_prec, pr_rec, _ = precision_recall_curve(y_test_occ, occ_probs)

    tn, fp, fn, tp = occ_cm.ravel()

    return {
        "classification": {
            "accuracy": cls_acc,
            "precision_weighted": cls_prec_w,
            "recall_weighted": cls_rec_w,
            "f1_weighted": cls_f1_w,
            "precision_macro": cls_prec_m,
            "recall_macro": cls_rec_m,
            "f1_macro": cls_f1_m,
            "confusion_matrix": cls_cm,
            "report": cls_report,
            "y_pred": y_pred_class,
            "probs": class_probs,
        },
        "occlusion": {
            "threshold": occ_threshold,
            "accuracy": occ_acc,
            "precision": occ_prec,
            "recall": occ_rec,
            "f1_score": occ_f1,
            "roc_auc": occ_roc_auc,
            "average_precision": occ_ap,
            "confusion_matrix": occ_cm,
            "tn": int(tn),
            "fp": int(fp),
            "fn": int(fn),
            "tp": int(tp),
            "fpr": fpr,
            "tpr": tpr,
            "pr_precision": pr_prec,
            "pr_recall": pr_rec,
            "y_pred": y_pred_occ,
            "probs": occ_probs,
        },
    }


def plot_training_curves(
    history: Dict[str, List[float]],
    figures_dir: str | Path,
) -> None:
    """Save loss, sign classification accuracy, and occlusion accuracy curves."""
    fig_path = Path(figures_dir)
    fig_path.mkdir(parents=True, exist_ok=True)
    epochs = range(1, len(history["loss"]) + 1)

    # 3. Training & Validation Loss Curves
    fig, axes = plt.subplots(1, 3, figsize=(16, 4.5))
    axes[0].plot(epochs, history["loss"], label="Train Total Loss", linewidth=2)
    axes[0].plot(epochs, history["val_loss"], label="Val Total Loss", linewidth=2)
    axes[0].set_title("Total Multi-Task Loss")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Loss")
    axes[0].legend()
    axes[0].grid(alpha=0.3)

    axes[1].plot(epochs, history["sign_class_loss"], label="Train Sign Loss", linewidth=2)
    axes[1].plot(epochs, history["val_sign_class_loss"], label="Val Sign Loss", linewidth=2)
    axes[1].set_title("Sign Classification Loss")
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("Sparse Categorical Crossentropy")
    axes[1].legend()
    axes[1].grid(alpha=0.3)

    axes[2].plot(epochs, history["occlusion_loss"], label="Train Occlusion Loss", linewidth=2)
    axes[2].plot(epochs, history["val_occlusion_loss"], label="Val Occlusion Loss", linewidth=2)
    axes[2].set_title("Occlusion Detection Loss")
    axes[2].set_xlabel("Epoch")
    axes[2].set_ylabel("Binary Crossentropy")
    axes[2].legend()
    axes[2].grid(alpha=0.3)

    plt.tight_layout()
    plt.savefig(fig_path / "training_validation_loss.png", dpi=180, bbox_inches="tight")
    plt.close(fig)

    # 4. Sign Classification Accuracy Curves
    fig, ax = plt.subplots(figsize=(7.5, 5))
    ax.plot(epochs, history["sign_class_accuracy"], label="Train Sign Accuracy", linewidth=2)
    ax.plot(epochs, history["val_sign_class_accuracy"], label="Val Sign Accuracy", linewidth=2)
    ax.set_title("Traffic-Sign Classification Accuracy")
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Accuracy")
    ax.legend()
    ax.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(fig_path / "classification_accuracy_curve.png", dpi=180, bbox_inches="tight")
    plt.close(fig)

    # 5. Occlusion Detection Accuracy Curves
    fig, ax = plt.subplots(figsize=(7.5, 5))
    ax.plot(epochs, history["occlusion_accuracy"], label="Train Occlusion Accuracy", linewidth=2)
    ax.plot(epochs, history["val_occlusion_accuracy"], label="Val Occlusion Accuracy", linewidth=2)
    ax.set_title("Occlusion Detection Accuracy")
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Accuracy")
    ax.legend()
    ax.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(fig_path / "occlusion_accuracy_curve.png", dpi=180, bbox_inches="tight")
    plt.close(fig)


def plot_evaluation_figures(
    eval_results: Dict[str, Any],
    figures_dir: str | Path,
) -> None:
    """Save confusion matrices, ROC curve, and Precision-Recall curve."""
    fig_path = Path(figures_dir)
    fig_path.mkdir(parents=True, exist_ok=True)

    # 6. Traffic-Sign Classification Confusion Matrix (row-normalized)
    cls_cm = eval_results["classification"]["confusion_matrix"]
    cls_cm_norm = cls_cm.astype(np.float32) / np.maximum(cls_cm.sum(axis=1, keepdims=True), 1)
    fig, ax = plt.subplots(figsize=(14, 12))
    sns.heatmap(cls_cm_norm, cmap="Blues", cbar=True, ax=ax, xticklabels=5, yticklabels=5)
    ax.set_title("Traffic-Sign Classification Confusion Matrix (Normalized, 43 Classes)")
    ax.set_xlabel("Predicted Class ID")
    ax.set_ylabel("True Class ID")
    plt.tight_layout()
    plt.savefig(fig_path / "classification_confusion_matrix.png", dpi=180, bbox_inches="tight")
    plt.close(fig)

    # 7. Occlusion Detection Confusion Matrix
    occ_cm = eval_results["occlusion"]["confusion_matrix"]
    fig, ax = plt.subplots(figsize=(6, 5))
    sns.heatmap(
        occ_cm,
        annot=True,
        fmt="d",
        cmap="Greens",
        xticklabels=["Not Occluded (0)", "Occluded (1)"],
        yticklabels=["Not Occluded (0)", "Occluded (1)"],
        ax=ax,
    )
    ax.set_title("Occlusion Detection Confusion Matrix (Threshold = 0.5)")
    ax.set_xlabel("Predicted Label")
    ax.set_ylabel("Actual Label")
    plt.tight_layout()
    plt.savefig(fig_path / "occlusion_confusion_matrix.png", dpi=180, bbox_inches="tight")
    plt.close(fig)

    # 8. Occlusion ROC Curve
    occ = eval_results["occlusion"]
    fig, ax = plt.subplots(figsize=(7, 5.5))
    ax.plot(
        occ["fpr"],
        occ["tpr"],
        linewidth=2,
        label=f"ROC Curve (AUC = {occ['roc_auc']:.4f})",
    )
    ax.plot([0, 1], [0, 1], "k--", linewidth=1, label="Random Baseline")
    ax.set_title("Occlusion Detection ROC Curve")
    ax.set_xlabel("False Positive Rate")
    ax.set_ylabel("True Positive Rate (Recall)")
    ax.legend(loc="lower right")
    ax.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(fig_path / "occlusion_roc_curve.png", dpi=180, bbox_inches="tight")
    plt.close(fig)

    # 9. Occlusion Precision-Recall Curve
    fig, ax = plt.subplots(figsize=(7, 5.5))
    ax.plot(
        occ["pr_recall"],
        occ["pr_precision"],
        linewidth=2,
        color="darkorange",
        label=f"PR Curve (AP = {occ['average_precision']:.4f})",
    )
    ax.set_title("Occlusion Detection Precision-Recall Curve")
    ax.set_xlabel("Recall")
    ax.set_ylabel("Precision")
    ax.legend(loc="lower left")
    ax.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(fig_path / "occlusion_pr_curve.png", dpi=180, bbox_inches="tight")
    plt.close(fig)
