"""Smart Algorithm Recommendation Engine for NeuroLab."""

from __future__ import annotations

from typing import Any, Dict, List
import numpy as np
from sklearn.linear_model import LogisticRegression


def _estimate_linear_separability(X: np.ndarray, y: np.ndarray) -> float:
    """Fast linear probe score to check if data is nearly linearly separable."""
    try:
        if len(np.unique(y)) < 2 or len(X) < 10:
            return 0.5
        clf = LogisticRegression(max_iter=200)
        clf.fit(X, y)
        return float(clf.score(X, y))
    except Exception:
        return 0.5


def recommend_algorithms(
    modality: str = "numerical",
    task_type: str = "classification",
    n_samples: int = 200,
    n_features: int = 10,
    n_classes: int = 2,
    tf_available: bool = True,
    has_gpu: bool = False,
    X_sample: np.ndarray | None = None,
    y_sample: np.ndarray | None = None,
) -> Dict[str, Any]:
    """Analyze dataset characteristics and return ranked algorithm recommendations."""
    recommendations: List[Dict[str, Any]] = []
    linear_probe = (
        _estimate_linear_separability(X_sample, y_sample)
        if (X_sample is not None and y_sample is not None and modality == "numerical" and task_type == "classification")
        else None
    )

    if modality == "medical_image":
        if n_samples < 150:
            recommendations.append(
                {
                    "algorithm": "Transfer Learning (MobileNetV2 / ResNet50)",
                    "engine": "TensorFlow/Keras" if tf_available else "NumPy Fallback",
                    "score": 96 if tf_available else 70,
                    "reason": (
                        f"Medical image datasets with {n_samples} samples benefit strongly from pre-trained "
                        "convolutional features (edges, textures) to prevent overfitting."
                    ),
                    "suggested_config": {
                        "architecture": "MobileNetV2",
                        "epochs": 15,
                        "learning_rate": 0.0005,
                        "dropout_rate": 0.3,
                        "batch_size": 16,
                    },
                }
            )
            recommendations.append(
                {
                    "algorithm": "Custom CNN from Scratch",
                    "engine": "TensorFlow/Keras" if tf_available else "NumPy Fallback",
                    "score": 84,
                    "reason": (
                        "A lightweight 3-block Conv2D + BatchNorm + Dropout network avoids memorizing small "
                        "datasets while learning domain-specific spatial patterns."
                    ),
                    "suggested_config": {
                        "architecture": "custom_cnn",
                        "epochs": 15,
                        "learning_rate": 0.001,
                        "dropout_rate": 0.25,
                        "batch_size": 16,
                    },
                }
            )
        else:
            recommendations.append(
                {
                    "algorithm": "Custom CNN from Scratch",
                    "engine": "TensorFlow/Keras" if tf_available else "NumPy Fallback",
                    "score": 94,
                    "reason": (
                        f"With {n_samples} image samples, a custom 3-block CNN with BatchNorm and MaxPooling "
                        "learns tailored spatial filters efficiently."
                    ),
                    "suggested_config": {
                        "architecture": "custom_cnn",
                        "epochs": 20,
                        "learning_rate": 0.001,
                        "dropout_rate": 0.25,
                        "batch_size": 32,
                    },
                }
            )
            recommendations.append(
                {
                    "algorithm": "Transfer Learning (MobileNetV2)",
                    "engine": "TensorFlow/Keras" if tf_available else "NumPy Fallback",
                    "score": 90,
                    "reason": "Provides fast convergence and strong generalization as a high-capacity baseline.",
                    "suggested_config": {
                        "architecture": "MobileNetV2",
                        "epochs": 12,
                        "learning_rate": 0.0005,
                        "dropout_rate": 0.3,
                        "batch_size": 32,
                    },
                }
            )
    else:
        # Numerical or Live Sensor tabular data
        if task_type == "regression":
            recommendations.append(
                {
                    "algorithm": "MLP Regressor (ReLU + Adam + L2)",
                    "engine": "NumPy" if n_samples < 2000 else ("TensorFlow/Keras" if tf_available else "NumPy"),
                    "score": 93,
                    "reason": (
                        f"Continuous target with {n_features} features across {n_samples} samples is best modeled "
                        "by an MLP with linear output layer and MSE loss."
                    ),
                    "suggested_config": {
                        "hidden_layers": [32, 16],
                        "hidden_activation": "relu",
                        "output_activation": "linear",
                        "loss": "mse",
                        "optimizer": "adam",
                        "learning_rate": 0.005,
                        "epochs": 120,
                        "batch_size": 32,
                        "l2_lambda": 0.001,
                        "dropout_rate": 0.0,
                        "use_batchnorm": False,
                    },
                }
            )
            recommendations.append(
                {
                    "algorithm": "Deep Regularized MLP (BatchNorm + Dropout)",
                    "engine": "TensorFlow/Keras" if tf_available else "NumPy",
                    "score": 86,
                    "reason": "Alternative deeper architecture when non-linear feature interactions are complex.",
                    "suggested_config": {
                        "hidden_layers": [64, 32, 16],
                        "hidden_activation": "relu",
                        "output_activation": "linear",
                        "loss": "mse",
                        "optimizer": "adam",
                        "learning_rate": 0.003,
                        "epochs": 150,
                        "batch_size": 32,
                        "l2_lambda": 0.005,
                        "dropout_rate": 0.15,
                        "use_batchnorm": True,
                    },
                }
            )
        else:
            # Classification
            if n_classes == 2 and linear_probe is not None and linear_probe >= 0.94:
                recommendations.append(
                    {
                        "algorithm": "Single-Layer Perceptron / Shallow Logistic MLP",
                        "engine": "NumPy",
                        "score": 94,
                        "reason": (
                            f"Linear probe achieved {linear_probe:.1%} accuracy, indicating high linear separability. "
                            "A Perceptron or single hidden layer avoids unnecessary complexity."
                        ),
                        "suggested_config": {
                            "hidden_layers": [8],
                            "hidden_activation": "tanh",
                            "output_activation": "sigmoid",
                            "loss": "bce",
                            "optimizer": "adam",
                            "learning_rate": 0.01,
                            "epochs": 80,
                            "batch_size": 16,
                            "l2_lambda": 0.0,
                            "dropout_rate": 0.0,
                            "use_batchnorm": False,
                        },
                    }
                )

            out_act = "sigmoid" if n_classes == 2 else "softmax"
            loss_fn = "bce" if n_classes == 2 else "cce"

            if n_samples < 500 or (n_features > n_samples * 0.2):
                recommendations.append(
                    {
                        "algorithm": "Regularized Shallow MLP (ReLU + L2 + Dropout)",
                        "engine": "NumPy",
                        "score": 95,
                        "reason": (
                            f"With {n_samples} samples and {n_features} features ({n_classes} classes), a compact "
                            "2-hidden-layer MLP with L2/Dropout captures non-linear boundaries while limiting overfitting."
                        ),
                        "suggested_config": {
                            "hidden_layers": [32, 16],
                            "hidden_activation": "relu",
                            "output_activation": out_act,
                            "loss": loss_fn,
                            "optimizer": "adam",
                            "learning_rate": 0.008,
                            "epochs": 120,
                            "batch_size": 16,
                            "l2_lambda": 0.002,
                            "dropout_rate": 0.15,
                            "use_batchnorm": False,
                        },
                    }
                )
            else:
                recommendations.append(
                    {
                        "algorithm": "Deep MLP + BatchNorm + ReLU",
                        "engine": "TensorFlow/Keras" if tf_available else "NumPy",
                        "score": 95,
                        "reason": (
                            f"Dataset size ({n_samples} samples) supports a deeper 3-layer network with BatchNorm "
                            "for fast, stable convergence without vanishing gradients."
                        ),
                        "suggested_config": {
                            "hidden_layers": [64, 32, 16],
                            "hidden_activation": "relu",
                            "output_activation": out_act,
                            "loss": loss_fn,
                            "optimizer": "adam",
                            "learning_rate": 0.005,
                            "epochs": 120,
                            "batch_size": 32,
                            "l2_lambda": 0.001,
                            "dropout_rate": 0.2,
                            "use_batchnorm": True,
                        },
                    }
                )

            # Always provide a clean alternative
            recommendations.append(
                {
                    "algorithm": "Deep Non-Linear MLP (Leaky ReLU + Mini-Batch SGD)",
                    "engine": "NumPy",
                    "score": 84,
                    "reason": (
                        "Good alternative to compare Adam vs Mini-Batch SGD dynamics and prevent dead neurons."
                    ),
                    "suggested_config": {
                        "hidden_layers": [24, 16, 8],
                        "hidden_activation": "leaky_relu",
                        "output_activation": out_act,
                        "loss": loss_fn,
                        "optimizer": "minibatch_sgd",
                        "learning_rate": 0.03,
                        "epochs": 150,
                        "batch_size": 16,
                        "l2_lambda": 0.0005,
                        "dropout_rate": 0.1,
                        "use_batchnorm": True,
                    },
                }
            )

    recommendations.sort(key=lambda r: r["score"], reverse=True)
    return {
        "analysis": {
            "modality": modality,
            "task_type": task_type,
            "n_samples": n_samples,
            "n_features": n_features,
            "n_classes": n_classes,
            "linear_probe_accuracy": linear_probe,
            "compute_profile": "GPU Accelerated" if has_gpu else ("CPU (TF + NumPy)" if tf_available else "CPU (NumPy Engine)"),
        },
        "primary": recommendations[0],
        "alternatives": recommendations[1:],
        "all_ranked": recommendations,
    }
