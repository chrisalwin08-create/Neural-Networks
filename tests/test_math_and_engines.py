"""Mathematical unit tests for NeuroLab activations, losses, NumPy engine, and TF engine."""

from __future__ import annotations

import numpy as np
import pytest

from core.activations import (
    leaky_relu,
    leaky_relu_derivative,
    relu,
    relu_derivative,
    sigmoid,
    sigmoid_derivative,
    softmax,
    tanh,
    tanh_derivative,
)
from core.losses import binary_cross_entropy, categorical_cross_entropy, compute_metrics, mse_loss
from core.numpy_nn import NumpyMLP, Perceptron
from core.tf_engine import TF_AVAILABLE, build_and_train_tf_cnn, build_and_train_tf_mlp


def test_activation_values_and_derivatives():
    z = np.array([-2.0, 0.0, 2.0])
    assert np.isclose(sigmoid(np.array([0.0]))[0], 0.5)
    assert np.isclose(sigmoid_derivative(np.array([0.0]))[0], 0.25)
    assert np.isclose(tanh(np.array([0.0]))[0], 0.0)
    assert np.isclose(tanh_derivative(np.array([0.0]))[0], 1.0)
    assert np.allclose(relu(z), [0.0, 0.0, 2.0])
    assert np.allclose(relu_derivative(z), [0.0, 0.0, 1.0])
    assert np.allclose(leaky_relu(z, alpha=0.1), [-0.2, 0.0, 2.0])
    assert np.allclose(leaky_relu_derivative(z, alpha=0.1), [0.1, 0.1, 1.0])

    sm = softmax(np.array([[1.0, 2.0, 3.0]]))
    assert np.isclose(np.sum(sm), 1.0)
    assert sm[0, 2] > sm[0, 1] > sm[0, 0]


def test_finite_difference_gradient_check_numpy_mlp():
    """Verify backpropagation dW matches numerical finite-difference gradient."""
    rng = np.random.default_rng(123)
    X = rng.normal(size=(4, 3))
    y = np.array([[0], [1], [1], [0]], dtype=float)

    net = NumpyMLP(
        layer_dims=[3, 4, 1],
        hidden_activation="tanh",
        output_activation="sigmoid",
        loss="bce",
        l2_lambda=0.01,
        random_state=123,
    )
    _, cache = net.forward(X, training=False)
    grads = net.backward(y, cache)

    eps = 1e-6
    for l_idx in range(net.num_layers):
        W = net.weights[l_idx]
        dW_analytic = grads["dW"][l_idx]
        for i in range(W.shape[0]):
            for j in range(W.shape[1]):
                orig = W[i, j]
                W[i, j] = orig + eps
                p_plus, _ = net.forward(X, training=False)
                loss_plus, _, _ = net.compute_total_loss(y, p_plus)

                W[i, j] = orig - eps
                p_minus, _ = net.forward(X, training=False)
                loss_minus, _, _ = net.compute_total_loss(y, p_minus)

                W[i, j] = orig
                num_grad = (loss_plus - loss_minus) / (2.0 * eps)
                assert np.isclose(dW_analytic[i, j], num_grad, atol=1e-5)


def test_perceptron_solves_and_gate_and_fails_xor():
    X = np.array([[0, 0], [0, 1], [1, 0], [1, 1]], dtype=float)
    y_and = np.array([0, 0, 0, 1])
    p_and = Perceptron(n_features=2, learning_rate=0.2, n_epochs=20)
    p_and.fit(X, y_and)
    assert np.array_equal(p_and.predict(X), y_and)

    y_xor = np.array([0, 1, 1, 0])
    p_xor = Perceptron(n_features=2, learning_rate=0.2, n_epochs=20)
    p_xor.fit(X, y_xor)
    assert np.mean(p_xor.predict(X) == y_xor) < 1.0


def test_mlp_solves_xor_and_dropout_inference_deterministic():
    X = np.array([[0, 0], [0, 1], [1, 0], [1, 1]], dtype=float)
    y = np.array([0, 1, 1, 0])
    mlp = NumpyMLP(
        layer_dims=[2, 8, 1],
        hidden_activation="tanh",
        output_activation="sigmoid",
        loss="bce",
        optimizer="adam",
        learning_rate=0.05,
        dropout_rate=0.2,
        use_batchnorm=True,
        random_state=42,
    )
    mlp.fit(X, y, epochs=180, batch_size=4)
    preds = mlp.predict(X)
    assert np.mean(preds == y) == 1.0

    # Inference must be deterministic (dropout off)
    p1 = mlp.predict_proba(X)
    p2 = mlp.predict_proba(X)
    assert np.allclose(p1, p2)


def test_vanishing_gradient_sigmoid_vs_relu():
    rng = np.random.default_rng(42)
    X = rng.normal(size=(32, 6))
    y = (rng.random(32) > 0.5).astype(int)

    sig_net = NumpyMLP([6, 16, 16, 16, 16, 16, 16, 1], hidden_activation="sigmoid", weight_init="xavier")
    relu_net = NumpyMLP([6, 16, 16, 16, 16, 16, 16, 1], hidden_activation="relu", weight_init="he")

    h_sig = sig_net.fit(X, y, epochs=2, batch_size=32)
    h_relu = relu_net.fit(X, y, epochs=2, batch_size=32)

    sig_ratio = h_sig["grad_norms"][-1][0] / max(h_sig["grad_norms"][-1][-1], 1e-12)
    relu_ratio = h_relu["grad_norms"][-1][0] / max(h_relu["grad_norms"][-1][-1], 1e-12)
    assert relu_ratio > sig_ratio


def test_loss_and_metrics():
    yt = np.array([0, 1, 1, 0])
    yp = np.array([0, 1, 0, 0])
    m, cm = compute_metrics(yt, yp, "classification")
    assert np.isclose(m["accuracy"], 0.75)
    assert cm.shape == (2, 2)

    reg_m, reg_cm = compute_metrics(np.array([1.0, 2.0, 3.0]), np.array([1.0, 2.0, 3.0]), "regression")
    assert reg_cm is None
    assert np.isclose(reg_m["r2"], 1.0)
    assert mse_loss(np.array([[1.0]]), np.array([[1.0]])) == 0.0
    assert binary_cross_entropy(np.array([[1.0]]), np.array([[0.99]])) < 0.02
    assert categorical_cross_entropy(np.array([[1.0, 0.0]]), np.array([[0.99, 0.01]])) < 0.02


@pytest.mark.skipif(not TF_AVAILABLE, reason="TensorFlow not available")
def test_tensorflow_mlp_and_cnn():
    rng = np.random.default_rng(0)
    X = rng.normal(size=(40, 4)).astype(np.float32)
    y = (X[:, 0] + X[:, 1] > 0).astype(int)
    res = build_and_train_tf_mlp(X[:30], y[:30], X[30:], y[30:], hidden_layers=[8], epochs=3, batch_size=10)
    assert len(res["y_pred"]) == 10
    assert res["params"] > 0

    X_img = rng.uniform(0, 1, size=(16, 32, 32, 3)).astype(np.float32)
    y_img = np.array([0, 1] * 8)
    cnn_res = build_and_train_tf_cnn(
        X_img[:12], y_img[:12], X_img[12:], y_img[12:], num_classes=2, architecture="custom_cnn", epochs=2, batch_size=4
    )
    assert len(cnn_res["y_pred"]) == 4
