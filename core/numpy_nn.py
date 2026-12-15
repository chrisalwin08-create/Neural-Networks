"""Pure-NumPy Neural Network Engine (Perceptron + Configurable MLP).

Supports:
- Perceptron with step activation & perceptron learning rule
- Multilayer Perceptron with arbitrary depth & width
- Activations: sigmoid, tanh, relu, leaky_relu, softmax, linear
- Losses: mse, bce, cce
- Optimizers: gd (batch), sgd, minibatch_sgd, momentum, adam
- L1 / L2 weight regularization
- Inverted Dropout (active in training, disabled in inference)
- Batch Normalization (forward & backward pass with running stats)
- Detailed forward/backward cache & layer-wise gradient norm tracking
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple
import time
import numpy as np

from core.activations import get_activation, sigmoid, softmax
from core.losses import (
    bce_sigmoid_grad,
    binary_cross_entropy,
    categorical_cross_entropy,
    categorical_cross_entropy_softmax_grad,
    mse_gradient,
    mse_loss,
    one_hot_encode,
)


@dataclass
class Perceptron:
    """Classic Rosenblatt Perceptron for binary classification (targets 0 or 1)."""

    n_features: int
    learning_rate: float = 0.1
    n_epochs: int = 25
    random_state: int = 42
    weights: np.ndarray = field(init=False)
    bias: float = field(init=False, default=0.0)
    history_: Dict[str, List[Any]] = field(init=False, default_factory=dict)

    def __post_init__(self) -> None:
        rng = np.random.default_rng(self.random_state)
        self.weights = rng.normal(0.0, 0.05, size=(self.n_features,))
        self.bias = 0.0
        self.history_ = {"epoch": [], "errors": [], "accuracy": [], "weights": [], "bias": []}

    def net_input(self, X: np.ndarray) -> np.ndarray:
        return np.dot(X, self.weights) + self.bias

    def predict(self, X: np.ndarray) -> np.ndarray:
        return np.where(self.net_input(X) >= 0.0, 1, 0)

    def fit(self, X: np.ndarray, y: np.ndarray) -> "Perceptron":
        X_arr = np.asarray(X, dtype=float)
        y_arr = np.asarray(y, dtype=int).ravel()
        self.history_ = {"epoch": [], "errors": [], "accuracy": [], "weights": [], "bias": []}

        for epoch in range(1, self.n_epochs + 1):
            errors = 0
            for xi, target in zip(X_arr, y_arr):
                pred = 1 if (np.dot(xi, self.weights) + self.bias) >= 0.0 else 0
                update = self.learning_rate * (target - pred)
                if update != 0.0:
                    self.weights += update * xi
                    self.bias += update
                    errors += 1
            preds = self.predict(X_arr)
            acc = float(np.mean(preds == y_arr))
            self.history_["epoch"].append(epoch)
            self.history_["errors"].append(errors)
            self.history_["accuracy"].append(acc)
            self.history_["weights"].append(self.weights.copy())
            self.history_["bias"].append(float(self.bias))
        return self

    def count_parameters(self) -> int:
        return int(self.n_features + 1)


class NumpyMLP:
    """Configurable Deep/Shallow Multilayer Perceptron built purely with NumPy."""

    def __init__(
        self,
        layer_dims: List[int],
        hidden_activation: str = "relu",
        output_activation: str = "sigmoid",
        loss: str = "bce",
        optimizer: str = "adam",
        learning_rate: float = 0.01,
        l1_lambda: float = 0.0,
        l2_lambda: float = 0.0,
        dropout_rate: float = 0.0,
        use_batchnorm: bool = False,
        leaky_alpha: float = 0.01,
        weight_init: str = "auto",
        random_state: int = 42,
    ) -> None:
        if len(layer_dims) < 2:
            raise ValueError("layer_dims must contain at least input and output dimensions.")
        self.layer_dims = [int(d) for d in layer_dims]
        self.num_layers = len(self.layer_dims) - 1
        self.hidden_activation = hidden_activation.lower()
        self.output_activation = output_activation.lower()
        self.loss_name = loss.lower()
        self.optimizer = optimizer.lower()
        self.learning_rate = float(learning_rate)
        self.l1_lambda = float(l1_lambda)
        self.l2_lambda = float(l2_lambda)
        self.dropout_rate = float(np.clip(dropout_rate, 0.0, 0.85))
        self.use_batchnorm = bool(use_batchnorm)
        self.leaky_alpha = float(leaky_alpha)
        self.weight_init = weight_init.lower()
        self.random_state = int(random_state)
        self.rng = np.random.default_rng(self.random_state)

        self.weights: List[np.ndarray] = []
        self.biases: List[np.ndarray] = []

        # BatchNorm parameters per hidden layer (0 .. num_layers - 2)
        self.gamma: List[np.ndarray] = []
        self.beta: List[np.ndarray] = []
        self.running_mean: List[np.ndarray] = []
        self.running_var: List[np.ndarray] = []

        # Optimizer state
        self._v_w: List[np.ndarray] = []
        self._v_b: List[np.ndarray] = []
        self._m_w: List[np.ndarray] = []
        self._m_b: List[np.ndarray] = []
        self._v_gamma: List[np.ndarray] = []
        self._v_beta: List[np.ndarray] = []
        self._m_gamma: List[np.ndarray] = []
        self._m_beta: List[np.ndarray] = []
        self._adam_t = 0

        self._init_parameters()

        # Diagnostic caches for educational visualizers
        self.last_cache: Dict[str, Any] = {}
        self.last_gradients: Dict[str, Any] = {}
        self.history_: Dict[str, List[Any]] = {}

    def _init_parameters(self) -> None:
        self.weights.clear()
        self.biases.clear()
        self.gamma.clear()
        self.beta.clear()
        self.running_mean.clear()
        self.running_var.clear()

        for idx in range(self.num_layers):
            fan_in = self.layer_dims[idx]
            fan_out = self.layer_dims[idx + 1]
            act = self.output_activation if idx == self.num_layers - 1 else self.hidden_activation

            init_mode = self.weight_init
            if init_mode == "auto":
                init_mode = "he" if act in ("relu", "leaky_relu") else "xavier"

            if init_mode == "he":
                std = np.sqrt(2.0 / max(fan_in, 1))
            elif init_mode == "xavier":
                std = np.sqrt(1.0 / max(fan_in, 1))
            elif init_mode == "small":
                std = 0.01
            elif init_mode == "large":
                std = 1.5
            else:
                std = np.sqrt(2.0 / (fan_in + fan_out))

            W = self.rng.normal(0.0, std, size=(fan_in, fan_out))
            b = np.zeros((1, fan_out), dtype=float)
            self.weights.append(W)
            self.biases.append(b)

            if idx < self.num_layers - 1:
                self.gamma.append(np.ones((1, fan_out), dtype=float))
                self.beta.append(np.zeros((1, fan_out), dtype=float))
                self.running_mean.append(np.zeros((1, fan_out), dtype=float))
                self.running_var.append(np.ones((1, fan_out), dtype=float))

        self._reset_optimizer_state()

    def _reset_optimizer_state(self) -> None:
        self._v_w = [np.zeros_like(w) for w in self.weights]
        self._v_b = [np.zeros_like(b) for b in self.biases]
        self._m_w = [np.zeros_like(w) for w in self.weights]
        self._m_b = [np.zeros_like(b) for b in self.biases]
        self._v_gamma = [np.zeros_like(g) for g in self.gamma]
        self._v_beta = [np.zeros_like(bt) for bt in self.beta]
        self._m_gamma = [np.zeros_like(g) for g in self.gamma]
        self._m_beta = [np.zeros_like(bt) for bt in self.beta]
        self._adam_t = 0

    def count_parameters(self) -> int:
        total = sum(w.size + b.size for w, b in zip(self.weights, self.biases))
        if self.use_batchnorm:
            total += sum(g.size + bt.size for g, bt in zip(self.gamma, self.beta))
        return int(total)

    def _apply_activation(self, z: np.ndarray, name: str) -> np.ndarray:
        fn, _ = get_activation(name, leaky_alpha=self.leaky_alpha)
        return fn(z)

    def _apply_activation_deriv(self, z: np.ndarray, name: str) -> np.ndarray:
        _, dfn = get_activation(name, leaky_alpha=self.leaky_alpha)
        return dfn(z)

    def forward(self, X: np.ndarray, training: bool = False) -> Tuple[np.ndarray, Dict[str, Any]]:
        """Run forward pass and store intermediate tensors for backprop and inspection."""
        A = np.asarray(X, dtype=float)
        activations: List[np.ndarray] = [A]
        pre_activations: List[np.ndarray] = []
        post_bn_pre_acts: List[np.ndarray] = []
        bn_caches: List[Optional[Dict[str, Any]]] = []
        dropout_masks: List[Optional[np.ndarray]] = []

        eps = 1e-5
        momentum = 0.9

        for idx in range(self.num_layers):
            Z_raw = A @ self.weights[idx] + self.biases[idx]
            pre_activations.append(Z_raw)

            is_hidden = idx < self.num_layers - 1
            if is_hidden and self.use_batchnorm:
                if training:
                    batch_mean = np.mean(Z_raw, axis=0, keepdims=True)
                    batch_var = np.var(Z_raw, axis=0, keepdims=True)
                    self.running_mean[idx] = momentum * self.running_mean[idx] + (1.0 - momentum) * batch_mean
                    self.running_var[idx] = momentum * self.running_var[idx] + (1.0 - momentum) * batch_var
                else:
                    batch_mean = self.running_mean[idx]
                    batch_var = self.running_var[idx]

                std_inv = 1.0 / np.sqrt(batch_var + eps)
                Z_hat = (Z_raw - batch_mean) * std_inv
                Z_eff = self.gamma[idx] * Z_hat + self.beta[idx]
                bn_caches.append(
                    {
                        "Z_raw": Z_raw,
                        "mean": batch_mean,
                        "var": batch_var,
                        "std_inv": std_inv,
                        "Z_hat": Z_hat,
                        "Z_out": Z_eff,
                    }
                )
            else:
                Z_eff = Z_raw
                bn_caches.append(None)

            post_bn_pre_acts.append(Z_eff)
            act_name = self.hidden_activation if is_hidden else self.output_activation
            A = self._apply_activation(Z_eff, act_name)

            if is_hidden and training and self.dropout_rate > 0.0:
                keep_prob = 1.0 - self.dropout_rate
                mask = (self.rng.random(A.shape) < keep_prob).astype(float) / keep_prob
                A = A * mask
                dropout_masks.append(mask)
            else:
                dropout_masks.append(None)

            activations.append(A)

        cache = {
            "activations": activations,
            "pre_activations": pre_activations,
            "post_bn_pre_acts": post_bn_pre_acts,
            "bn_caches": bn_caches,
            "dropout_masks": dropout_masks,
            "training": training,
        }
        self.last_cache = cache
        return A, cache

    def compute_total_loss(self, y_true: np.ndarray, y_pred: np.ndarray) -> Tuple[float, float, float]:
        """Return (total_loss, data_loss, reg_loss)."""
        if self.loss_name == "mse":
            data_loss = mse_loss(y_true, y_pred)
        elif self.loss_name == "bce":
            data_loss = binary_cross_entropy(y_true, y_pred)
        elif self.loss_name == "cce":
            data_loss = categorical_cross_entropy(y_true, y_pred)
        else:
            raise ValueError(f"Unsupported loss: {self.loss_name}")

        reg_loss = 0.0
        if self.l1_lambda > 0.0:
            reg_loss += self.l1_lambda * sum(float(np.sum(np.abs(w))) for w in self.weights)
        if self.l2_lambda > 0.0:
            reg_loss += 0.5 * self.l2_lambda * sum(float(np.sum(w ** 2)) for w in self.weights)

        return float(data_loss + reg_loss), float(data_loss), float(reg_loss)

    def backward(self, y_true: np.ndarray, cache: Dict[str, Any]) -> Dict[str, Any]:
        """Compute exact gradients via backpropagation."""
        activations = cache["activations"]
        post_bn_pre_acts = cache["post_bn_pre_acts"]
        bn_caches = cache["bn_caches"]
        dropout_masks = cache["dropout_masks"]

        y_pred = activations[-1]
        n_samples = y_true.shape[0]

        dW_list: List[Optional[np.ndarray]] = [None] * self.num_layers
        db_list: List[Optional[np.ndarray]] = [None] * self.num_layers
        delta_list: List[Optional[np.ndarray]] = [None] * self.num_layers
        dgamma_list: List[Optional[np.ndarray]] = [None] * max(self.num_layers - 1, 0)
        dbeta_list: List[Optional[np.ndarray]] = [None] * max(self.num_layers - 1, 0)

        # Output layer delta dL/dZ_L
        if self.loss_name == "cce" and self.output_activation == "softmax":
            delta = categorical_cross_entropy_softmax_grad(y_true, y_pred)
        elif self.loss_name == "bce" and self.output_activation == "sigmoid":
            delta = bce_sigmoid_grad(y_true, y_pred)
        elif self.loss_name == "mse":
            dA = mse_gradient(y_true, y_pred)
            delta = dA * self._apply_activation_deriv(post_bn_pre_acts[-1], self.output_activation)
        elif self.loss_name == "bce":
            p = np.clip(y_pred, 1e-12, 1.0 - 1e-12)
            dA = (-(y_true / p) + ((1.0 - y_true) / (1.0 - p))) / max(n_samples, 1)
            delta = dA * self._apply_activation_deriv(post_bn_pre_acts[-1], self.output_activation)
        else:
            p = np.clip(y_pred, 1e-12, 1.0 - 1e-12)
            dA = (-y_true / p) / max(n_samples, 1)
            delta = dA * self._apply_activation_deriv(post_bn_pre_acts[-1], self.output_activation)

        for idx in reversed(range(self.num_layers)):
            A_prev = activations[idx]
            delta_list[idx] = delta

            dW = A_prev.T @ delta
            if self.l2_lambda > 0.0:
                dW = dW + self.l2_lambda * self.weights[idx]
            if self.l1_lambda > 0.0:
                dW = dW + self.l1_lambda * np.sign(self.weights[idx])
            db = np.sum(delta, axis=0, keepdims=True)

            dW_list[idx] = dW
            db_list[idx] = db

            if idx > 0:
                dA_prev = delta @ self.weights[idx].T
                mask = dropout_masks[idx - 1]
                if mask is not None:
                    dA_prev = dA_prev * mask

                dZ_eff = dA_prev * self._apply_activation_deriv(
                    post_bn_pre_acts[idx - 1], self.hidden_activation
                )

                bn_cache = bn_caches[idx - 1]
                if bn_cache is not None:
                    m = float(dZ_eff.shape[0])
                    Z_hat = bn_cache["Z_hat"]
                    std_inv = bn_cache["std_inv"]
                    Z_centered = bn_cache["Z_raw"] - bn_cache["mean"]

                    dgamma = np.sum(dZ_eff * Z_hat, axis=0, keepdims=True)
                    dbeta = np.sum(dZ_eff, axis=0, keepdims=True)
                    dgamma_list[idx - 1] = dgamma
                    dbeta_list[idx - 1] = dbeta

                    dZ_hat = dZ_eff * self.gamma[idx - 1]
                    dvar = np.sum(dZ_hat * Z_centered * (-0.5) * (std_inv ** 3), axis=0, keepdims=True)
                    dmean = (
                        np.sum(dZ_hat * (-std_inv), axis=0, keepdims=True)
                        + dvar * np.mean(-2.0 * Z_centered, axis=0, keepdims=True)
                    )
                    delta = dZ_hat * std_inv + dvar * 2.0 * Z_centered / max(m, 1.0) + dmean / max(m, 1.0)
                else:
                    delta = dZ_eff

        grad_norms = [float(np.linalg.norm(dw)) for dw in dW_list if dw is not None]
        grad_means = [float(np.mean(np.abs(dw))) for dw in dW_list if dw is not None]

        grads = {
            "dW": dW_list,
            "db": db_list,
            "deltas": delta_list,
            "dgamma": dgamma_list,
            "dbeta": dbeta_list,
            "grad_norms": grad_norms,
            "grad_means": grad_means,
        }
        self.last_gradients = grads
        return grads

    def apply_gradients(self, grads: Dict[str, Any]) -> None:
        """Update weights, biases, and optional BatchNorm params with selected optimizer."""
        dW_list = grads["dW"]
        db_list = grads["db"]
        lr = self.learning_rate

        if self.optimizer == "adam":
            self._adam_t += 1
            beta1, beta2, eps = 0.9, 0.999, 1e-8
            for i in range(self.num_layers):
                dw = np.clip(dW_list[i], -10.0, 10.0)
                db = np.clip(db_list[i], -10.0, 10.0)
                self._m_w[i] = beta1 * self._m_w[i] + (1.0 - beta1) * dw
                self._v_w[i] = beta2 * self._v_w[i] + (1.0 - beta2) * (dw ** 2)
                mw_hat = self._m_w[i] / (1.0 - beta1 ** self._adam_t)
                vw_hat = self._v_w[i] / (1.0 - beta2 ** self._adam_t)
                self.weights[i] -= lr * mw_hat / (np.sqrt(vw_hat) + eps)

                self._m_b[i] = beta1 * self._m_b[i] + (1.0 - beta1) * db
                self._v_b[i] = beta2 * self._v_b[i] + (1.0 - beta2) * (db ** 2)
                mb_hat = self._m_b[i] / (1.0 - beta1 ** self._adam_t)
                vb_hat = self._v_b[i] / (1.0 - beta2 ** self._adam_t)
                self.biases[i] -= lr * mb_hat / (np.sqrt(vb_hat) + eps)

                if self.use_batchnorm and i < self.num_layers - 1 and grads["dgamma"][i] is not None:
                    dg = grads["dgamma"][i]
                    dbt = grads["dbeta"][i]
                    self._m_gamma[i] = beta1 * self._m_gamma[i] + (1.0 - beta1) * dg
                    self._v_gamma[i] = beta2 * self._v_gamma[i] + (1.0 - beta2) * (dg ** 2)
                    self.gamma[i] -= lr * (self._m_gamma[i] / (1.0 - beta1 ** self._adam_t)) / (
                        np.sqrt(self._v_gamma[i] / (1.0 - beta2 ** self._adam_t)) + eps
                    )
                    self._m_beta[i] = beta1 * self._m_beta[i] + (1.0 - beta1) * dbt
                    self._v_beta[i] = beta2 * self._v_beta[i] + (1.0 - beta2) * (dbt ** 2)
                    self.beta[i] -= lr * (self._m_beta[i] / (1.0 - beta1 ** self._adam_t)) / (
                        np.sqrt(self._v_beta[i] / (1.0 - beta2 ** self._adam_t)) + eps
                    )
        elif self.optimizer == "momentum":
            mu = 0.9
            for i in range(self.num_layers):
                dw = np.clip(dW_list[i], -10.0, 10.0)
                db = np.clip(db_list[i], -10.0, 10.0)
                self._v_w[i] = mu * self._v_w[i] - lr * dw
                self._v_b[i] = mu * self._v_b[i] - lr * db
                self.weights[i] += self._v_w[i]
                self.biases[i] += self._v_b[i]
                if self.use_batchnorm and i < self.num_layers - 1 and grads["dgamma"][i] is not None:
                    self.gamma[i] -= lr * grads["dgamma"][i]
                    self.beta[i] -= lr * grads["dbeta"][i]
        else:
            # gd, sgd, minibatch_sgd
            for i in range(self.num_layers):
                dw = np.clip(dW_list[i], -10.0, 10.0)
                db = np.clip(db_list[i], -10.0, 10.0)
                self.weights[i] -= lr * dw
                self.biases[i] -= lr * db
                if self.use_batchnorm and i < self.num_layers - 1 and grads["dgamma"][i] is not None:
                    self.gamma[i] -= lr * grads["dgamma"][i]
                    self.beta[i] -= lr * grads["dbeta"][i]

    def _prepare_targets(self, y: np.ndarray) -> np.ndarray:
        y_arr = np.asarray(y)
        if self.loss_name == "cce":
            num_classes = self.layer_dims[-1]
            if y_arr.ndim == 2 and y_arr.shape[1] == num_classes:
                return y_arr.astype(float)
            return one_hot_encode(y_arr, num_classes)
        return y_arr.astype(float).reshape(-1, self.layer_dims[-1])

    def _evaluate_metric(self, y_raw: np.ndarray, y_pred: np.ndarray) -> float:
        if self.loss_name == "mse" and self.output_activation == "linear":
            return float(mse_loss(y_raw.reshape(-1, self.layer_dims[-1]), y_pred))
        if self.output_activation == "softmax" or self.loss_name == "cce":
            preds = np.argmax(y_pred, axis=1)
            targets = np.argmax(y_raw, axis=1) if y_raw.ndim == 2 and y_raw.shape[1] > 1 else y_raw.ravel()
            return float(np.mean(preds == targets))
        preds = (y_pred.ravel() >= 0.5).astype(int)
        return float(np.mean(preds == y_raw.ravel().astype(int)))

    def fit(
        self,
        X_train: np.ndarray,
        y_train: np.ndarray,
        X_val: Optional[np.ndarray] = None,
        y_val: Optional[np.ndarray] = None,
        epochs: int = 100,
        batch_size: int = 32,
        early_stopping_patience: Optional[int] = None,
    ) -> Dict[str, List[Any]]:
        """Train network and return comprehensive training history."""
        X_tr = np.asarray(X_train, dtype=float)
        y_tr_raw = np.asarray(y_train)
        y_tr = self._prepare_targets(y_tr_raw)

        has_val = X_val is not None and y_val is not None
        if has_val:
            X_v = np.asarray(X_val, dtype=float)
            y_v_raw = np.asarray(y_val)
            y_v = self._prepare_targets(y_v_raw)
        else:
            X_v = None
            y_v_raw = None
            y_v = None

        n_samples = X_tr.shape[0]
        if self.optimizer == "gd":
            eff_batch = n_samples
        elif self.optimizer == "sgd":
            eff_batch = 1
        else:
            eff_batch = max(1, min(int(batch_size), n_samples))

        history: Dict[str, List[Any]] = {
            "epoch": [],
            "train_loss": [],
            "val_loss": [],
            "train_metric": [],
            "val_metric": [],
            "grad_norms": [],
            "weight_l2": [],
            "elapsed_sec": [],
        }

        best_val = np.inf
        patience_cnt = 0
        t0 = time.perf_counter()

        for epoch in range(1, int(epochs) + 1):
            indices = self.rng.permutation(n_samples)
            epoch_grad_norms: List[List[float]] = []

            for start in range(0, n_samples, eff_batch):
                batch_idx = indices[start : start + eff_batch]
                xb = X_tr[batch_idx]
                yb = y_tr[batch_idx]
                _, cache = self.forward(xb, training=True)
                grads = self.backward(yb, cache)
                epoch_grad_norms.append(grads["grad_norms"])
                self.apply_gradients(grads)

            # Evaluate in inference mode (dropout disabled, BN uses running stats)
            tr_pred, _ = self.forward(X_tr, training=False)
            tr_loss, _, _ = self.compute_total_loss(y_tr, tr_pred)
            tr_metric = self._evaluate_metric(y_tr_raw, tr_pred)

            if has_val and X_v is not None and y_v is not None and y_v_raw is not None:
                val_pred, _ = self.forward(X_v, training=False)
                val_loss, _, _ = self.compute_total_loss(y_v, val_pred)
                val_metric = self._evaluate_metric(y_v_raw, val_pred)
            else:
                val_loss = tr_loss
                val_metric = tr_metric

            mean_gn = np.mean(np.array(epoch_grad_norms), axis=0).tolist() if epoch_grad_norms else []
            w_l2 = float(np.sqrt(sum(np.sum(w ** 2) for w in self.weights)))

            history["epoch"].append(epoch)
            history["train_loss"].append(tr_loss)
            history["val_loss"].append(val_loss)
            history["train_metric"].append(tr_metric)
            history["val_metric"].append(val_metric)
            history["grad_norms"].append(mean_gn)
            history["weight_l2"].append(w_l2)
            history["elapsed_sec"].append(time.perf_counter() - t0)

            if early_stopping_patience is not None and has_val:
                if val_loss < best_val - 1e-6:
                    best_val = val_loss
                    patience_cnt = 0
                else:
                    patience_cnt += 1
                    if patience_cnt >= early_stopping_patience:
                        break

        # Refresh diagnostic cache on training batch for visualizers
        self.forward(X_tr[: min(len(X_tr), 64)], training=False)
        self.history_ = history
        return history

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        """Inference forward pass (dropout disabled)."""
        preds, _ = self.forward(np.asarray(X, dtype=float), training=False)
        return preds

    def predict(self, X: np.ndarray) -> np.ndarray:
        """Return discrete class labels or continuous predictions."""
        probs = self.predict_proba(X)
        if self.output_activation == "linear" and self.loss_name == "mse":
            return probs.ravel()
        if self.output_activation == "softmax" or probs.shape[1] > 1:
            return np.argmax(probs, axis=1)
        return (probs.ravel() >= 0.5).astype(int)

    def step_by_step_trace(self, X_sample: np.ndarray, y_sample: np.ndarray) -> Dict[str, Any]:
        """Execute a single forward + backward step without mutating weights, returning full math trace."""
        X_in = np.asarray(X_sample, dtype=float).reshape(1, -1)
        y_t = self._prepare_targets(np.asarray(y_sample).reshape(1, -1))

        old_w = [w.copy() for w in self.weights]
        old_b = [b.copy() for b in self.biases]

        y_pred, cache = self.forward(X_in, training=False)
        total_loss, data_loss, reg_loss = self.compute_total_loss(y_t, y_pred)
        grads = self.backward(y_t, cache)

        updated_w = [w - self.learning_rate * np.clip(dw, -10.0, 10.0) for w, dw in zip(old_w, grads["dW"])]
        updated_b = [b - self.learning_rate * np.clip(db, -10.0, 10.0) for b, db in zip(old_b, grads["db"])]

        return {
            "x": X_in,
            "y_true": y_t,
            "y_pred": y_pred,
            "total_loss": total_loss,
            "data_loss": data_loss,
            "reg_loss": reg_loss,
            "pre_activations": [z.copy() for z in cache["pre_activations"]],
            "activations": [a.copy() for a in cache["activations"]],
            "deltas": [d.copy() for d in grads["deltas"]],
            "dW": [dw.copy() for dw in grads["dW"]],
            "db": [db.copy() for db in grads["db"]],
            "weights_before": old_w,
            "biases_before": old_b,
            "weights_after": updated_w,
            "biases_after": updated_b,
        }
