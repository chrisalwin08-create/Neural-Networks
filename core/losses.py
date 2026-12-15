"""Loss functions and their gradients for NeuroLab NumPy engine."""

from __future__ import annotations

from typing import Tuple
import numpy as np


EPS = 1e-12


def mse_loss(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """Mean Squared Error: 0.5 * mean((y_pred - y_true)^2)."""
    diff = y_pred - y_true
    return float(0.5 * np.mean(diff ** 2))


def mse_gradient(y_true: np.ndarray, y_pred: np.ndarray) -> np.ndarray:
    """Gradient of 0.5 * mean((y_pred - y_true)^2) wrt y_pred."""
    n = y_true.shape[0]
    return (y_pred - y_true) / max(n, 1)


def binary_cross_entropy(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """Binary Cross-Entropy loss with numerical clipping."""
    p = np.clip(y_pred, EPS, 1.0 - EPS)
    loss = -(y_true * np.log(p) + (1.0 - y_true) * np.log(1.0 - p))
    return float(np.mean(loss))


def binary_cross_entropy_gradient(y_true: np.ndarray, y_pred: np.ndarray) -> np.ndarray:
    """Gradient of BCE wrt predicted probability y_pred."""
    n = y_true.shape[0]
    p = np.clip(y_pred, EPS, 1.0 - EPS)
    return (-(y_true / p) + ((1.0 - y_true) / (1.0 - p))) / max(n, 1)


def categorical_cross_entropy(y_true_onehot: np.ndarray, y_pred: np.ndarray) -> float:
    """Categorical Cross-Entropy for one-hot encoded targets."""
    p = np.clip(y_pred, EPS, 1.0 - EPS)
    loss = -np.sum(y_true_onehot * np.log(p), axis=1)
    return float(np.mean(loss))


def categorical_cross_entropy_softmax_grad(
    y_true_onehot: np.ndarray, y_pred_probs: np.ndarray
) -> np.ndarray:
    """Combined gradient dL/dz for Softmax + Categorical Cross-Entropy."""
    n = y_true_onehot.shape[0]
    return (y_pred_probs - y_true_onehot) / max(n, 1)


def bce_sigmoid_grad(y_true: np.ndarray, y_pred_probs: np.ndarray) -> np.ndarray:
    """Combined gradient dL/dz for Sigmoid + Binary Cross-Entropy."""
    n = y_true.shape[0]
    return (y_pred_probs - y_true) / max(n, 1)


def compute_loss(
    loss_name: str, y_true: np.ndarray, y_pred: np.ndarray
) -> float:
    """Dispatch loss calculation by name ('mse', 'bce', 'cce')."""
    key = loss_name.lower()
    if key == "mse":
        return mse_loss(y_true, y_pred)
    if key == "bce":
        return binary_cross_entropy(y_true, y_pred)
    if key == "cce":
        return categorical_cross_entropy(y_true, y_pred)
    raise ValueError(f"Unsupported loss function: {loss_name}")


def one_hot_encode(y: np.ndarray, num_classes: int) -> np.ndarray:
    """Convert integer labels (N,) to one-hot matrix (N, C)."""
    y_int = np.asarray(y, dtype=int).ravel()
    out = np.zeros((y_int.shape[0], num_classes), dtype=float)
    out[np.arange(y_int.shape[0]), y_int] = 1.0
    return out


def compute_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    task_type: str = "classification",
) -> Tuple[dict, np.ndarray | None]:
    """Compute real evaluation metrics using scikit-learn or NumPy fallback."""
    from sklearn.metrics import (
        accuracy_score,
        confusion_matrix,
        f1_score,
        mean_absolute_error,
        mean_squared_error,
        precision_score,
        r2_score,
        recall_score,
    )

    if task_type == "regression":
        yt = np.asarray(y_true, dtype=float).ravel()
        yp = np.asarray(y_pred, dtype=float).ravel()
        mse = float(mean_squared_error(yt, yp))
        rmse = float(np.sqrt(mse))
        mae = float(mean_absolute_error(yt, yp))
        r2 = float(r2_score(yt, yp)) if len(yt) > 1 else 0.0
        return {"mse": mse, "rmse": rmse, "mae": mae, "r2": r2}, None

    yt = np.asarray(y_true, dtype=int).ravel()
    yp = np.asarray(y_pred, dtype=int).ravel()
    avg = "binary" if len(np.unique(yt)) <= 2 and set(np.unique(yt)).issubset({0, 1}) else "weighted"
    metrics = {
        "accuracy": float(accuracy_score(yt, yp)),
        "precision": float(precision_score(yt, yp, average=avg, zero_division=0)),
        "recall": float(recall_score(yt, yp, average=avg, zero_division=0)),
        "f1": float(f1_score(yt, yp, average=avg, zero_division=0)),
    }
    cm = confusion_matrix(yt, yp)
    return metrics, cm
