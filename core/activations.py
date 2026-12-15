"""Mathematical activation functions and their derivatives for NeuroLab."""

from __future__ import annotations

from typing import Callable, Dict, Tuple
import numpy as np


def step(x: np.ndarray) -> np.ndarray:
    """Binary step activation function."""
    return np.where(x >= 0.0, 1.0, 0.0)


def step_derivative(x: np.ndarray) -> np.ndarray:
    """Derivative of step function (0 everywhere except undefined at 0)."""
    return np.zeros_like(x, dtype=float)


def linear(x: np.ndarray) -> np.ndarray:
    """Identity / linear activation."""
    return np.asarray(x, dtype=float)


def linear_derivative(x: np.ndarray) -> np.ndarray:
    """Derivative of linear activation."""
    return np.ones_like(x, dtype=float)


def sigmoid(x: np.ndarray) -> np.ndarray:
    """Numerically stable sigmoid activation."""
    x_clip = np.clip(x, -500.0, 500.0)
    return 1.0 / (1.0 + np.exp(-x_clip))


def sigmoid_derivative(x: np.ndarray) -> np.ndarray:
    """Derivative of sigmoid with respect to pre-activation x."""
    s = sigmoid(x)
    return s * (1.0 - s)


def tanh(x: np.ndarray) -> np.ndarray:
    """Hyperbolic tangent activation."""
    return np.tanh(np.clip(x, -500.0, 500.0))


def tanh_derivative(x: np.ndarray) -> np.ndarray:
    """Derivative of tanh with respect to pre-activation x."""
    t = tanh(x)
    return 1.0 - t ** 2


def relu(x: np.ndarray) -> np.ndarray:
    """Rectified Linear Unit activation."""
    return np.maximum(0.0, x)


def relu_derivative(x: np.ndarray) -> np.ndarray:
    """Subgradient of ReLU with respect to pre-activation x."""
    return np.where(x > 0.0, 1.0, 0.0)


def leaky_relu(x: np.ndarray, alpha: float = 0.01) -> np.ndarray:
    """Leaky ReLU activation with configurable negative slope alpha."""
    return np.where(x > 0.0, x, alpha * x)


def leaky_relu_derivative(x: np.ndarray, alpha: float = 0.01) -> np.ndarray:
    """Derivative of Leaky ReLU with respect to pre-activation x."""
    return np.where(x > 0.0, 1.0, alpha)


def softmax(x: np.ndarray) -> np.ndarray:
    """Numerically stable softmax over the last axis."""
    x_arr = np.asarray(x, dtype=float)
    if x_arr.ndim == 1:
        shifted = x_arr - np.max(x_arr)
        exp_x = np.exp(np.clip(shifted, -500.0, 500.0))
        return exp_x / np.sum(exp_x)
    shifted = x_arr - np.max(x_arr, axis=-1, keepdims=True)
    exp_x = np.exp(np.clip(shifted, -500.0, 500.0))
    return exp_x / np.sum(exp_x, axis=-1, keepdims=True)


def softmax_derivative_diag(x: np.ndarray) -> np.ndarray:
    """Element-wise s*(1-s) diagonal approximation for display purposes."""
    s = softmax(x)
    return s * (1.0 - s)


def get_activation(
    name: str, leaky_alpha: float = 0.01
) -> Tuple[Callable[[np.ndarray], np.ndarray], Callable[[np.ndarray], np.ndarray]]:
    """Return (activation_fn, derivative_fn) pair by name."""
    key = name.strip().lower().replace(" ", "_")
    mapping: Dict[str, Tuple[Callable[[np.ndarray], np.ndarray], Callable[[np.ndarray], np.ndarray]]] = {
        "step": (step, step_derivative),
        "linear": (linear, linear_derivative),
        "sigmoid": (sigmoid, sigmoid_derivative),
        "tanh": (tanh, tanh_derivative),
        "relu": (relu, relu_derivative),
        "leaky_relu": (
            lambda z: leaky_relu(z, alpha=leaky_alpha),
            lambda z: leaky_relu_derivative(z, alpha=leaky_alpha),
        ),
        "softmax": (softmax, softmax_derivative_diag),
    }
    if key not in mapping:
        raise ValueError(f"Unsupported activation function: {name}")
    return mapping[key]


ACTIVATION_METADATA: Dict[str, Dict[str, str]] = {
    "sigmoid": {
        "name": "Sigmoid",
        "formula": r"\sigma(z) = \frac{1}{1 + e^{-z}}",
        "derivative": r"\sigma'(z) = \sigma(z)(1 - \sigma(z))",
        "range": "(0, 1)",
        "use_case": "Binary output probabilities; classic hidden units (prone to vanishing gradients).",
    },
    "tanh": {
        "name": "Tanh",
        "formula": r"\tanh(z) = \frac{e^{z} - e^{-z}}{e^{z} + e^{-z}}",
        "derivative": r"\tanh'(z) = 1 - \tanh^2(z)",
        "range": "(-1, 1)",
        "use_case": "Zero-centered hidden layers in shallow networks; still saturates at extremes.",
    },
    "relu": {
        "name": "ReLU",
        "formula": r"\text{ReLU}(z) = \max(0, z)",
        "derivative": r"\text{ReLU}'(z) = \begin{cases} 1 & z > 0 \\ 0 & z \le 0 \end{cases}",
        "range": "[0, ∞)",
        "use_case": "Default hidden layer activation for deep networks; avoids positive saturation.",
    },
    "leaky_relu": {
        "name": "Leaky ReLU",
        "formula": r"f(z) = \max(\alpha z, z),\ \alpha=0.01",
        "derivative": r"f'(z) = \begin{cases} 1 & z > 0 \\ \alpha & z \le 0 \end{cases}",
        "range": "(-∞, ∞)",
        "use_case": "Prevents 'dying ReLU' problem by allowing small negative gradient flow.",
    },
    "softmax": {
        "name": "Softmax",
        "formula": r"\text{Softmax}(z_i) = \frac{e^{z_i}}{\sum_j e^{z_j}}",
        "derivative": r"\frac{\partial S_i}{\partial z_j} = S_i(\delta_{ij} - S_j)",
        "range": "(0, 1), Σ=1",
        "use_case": "Multi-class classification output layer producing a probability distribution.",
    },
    "linear": {
        "name": "Linear (Identity)",
        "formula": r"f(z) = z",
        "derivative": r"f'(z) = 1",
        "range": "(-∞, ∞)",
        "use_case": "Regression output layer predicting continuous unbounded targets.",
    },
}
