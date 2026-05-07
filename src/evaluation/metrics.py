"""
Evaluation metrics for classification, segmentation, and severity.
"""

import numpy as np
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    balanced_accuracy_score,
    confusion_matrix,
)


def compute_classification_metrics(
    y_true: list | np.ndarray,
    y_pred: list | np.ndarray,
) -> dict[str, float]:
    """
    Compute classification metrics.

    Returns:
        dict with accuracy, f1 (macro), balanced_accuracy
    """
    y_true = np.array(y_true)
    y_pred = np.array(y_pred)

    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "f1": float(f1_score(y_true, y_pred, average="macro", zero_division=0)),
        "balanced_accuracy": float(balanced_accuracy_score(y_true, y_pred)),
    }


def compute_confusion_matrix(
    y_true: list | np.ndarray,
    y_pred: list | np.ndarray,
    class_names: list[str] | None = None,
) -> np.ndarray:
    """Compute confusion matrix."""
    return confusion_matrix(y_true, y_pred)


def compute_segmentation_metrics(
    mask_true: np.ndarray,
    mask_pred: np.ndarray,
    num_classes: int = 3,
) -> dict[str, float]:
    """
    Compute segmentation metrics (IoU / Dice per class).

    Args:
        mask_true: (N, H, W) ground truth masks
        mask_pred: (N, H, W) predicted masks
        num_classes: number of segmentation classes

    Returns:
        dict with mean_iou, mean_dice, and per-class values
    """
    ious = []
    dices = []

    for c in range(num_classes):
        pred_c = (mask_pred == c).astype(np.float32)
        true_c = (mask_true == c).astype(np.float32)

        intersection = (pred_c * true_c).sum()
        union = pred_c.sum() + true_c.sum() - intersection

        iou = intersection / max(union, 1e-8)
        dice = 2 * intersection / max(pred_c.sum() + true_c.sum(), 1e-8)

        ious.append(float(iou))
        dices.append(float(dice))

    return {
        "mean_iou": float(np.mean(ious)),
        "mean_dice": float(np.mean(dices)),
        "per_class_iou": ious,
        "per_class_dice": dices,
    }


def compute_severity_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    mode: str = "classification",
) -> dict[str, float]:
    """
    Compute severity estimation metrics.

    Args:
        y_true: ground truth severity values
        y_pred: predicted severity values
        mode: 'regression' or 'classification'
    """
    y_true = np.array(y_true)
    y_pred = np.array(y_pred)

    if mode == "regression":
        mae = float(np.mean(np.abs(y_true - y_pred)))
        rmse = float(np.sqrt(np.mean((y_true - y_pred) ** 2)))
        return {"severity_mae": mae, "severity_rmse": rmse}
    else:
        acc = float(accuracy_score(y_true, y_pred))
        f1 = float(f1_score(y_true, y_pred, average="macro", zero_division=0))
        return {"severity_accuracy": acc, "severity_f1": f1}
