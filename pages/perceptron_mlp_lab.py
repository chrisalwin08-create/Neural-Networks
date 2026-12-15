"""Perceptron & Multilayer Perceptron (MLP) Interactive Lab (UNIT V Topics 1 & 2)."""

from __future__ import annotations

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from core.losses import compute_metrics
from core.numpy_nn import NumpyMLP, Perceptron
from modules.data_pipeline import load_sample_dataset
from utils.ui_components import get_theme, render_kpi_row, render_page_header
from visualizations.nn_visualizer import build_network_graph, plot_decision_boundary_2d


def _generate_gate_dataset(gate: str, n_samples: int = 160, noise: float = 0.12, seed: int = 42):
    rng = np.random.default_rng(seed)
    pts = np.array([[0.0, 0.0], [0.0, 1.0], [1.0, 0.0], [1.0, 1.0]])
    gate_map = {
        "AND Gate (Linearly Separable)": [0, 0, 0, 1],
        "OR Gate (Linearly Separable)": [0, 1, 1, 1],
        "NAND Gate (Linearly Separable)": [1, 1, 1, 0],
        "XOR Gate (Non-Linear)": [0, 1, 1, 0],
    }
    labels = gate_map[gate]
    X_list, y_list = [], []
    per_corner = max(10, n_samples // 4)
    for pt, lbl in zip(pts, labels):
        X_list.append(pt + rng.normal(0.0, noise, size=(per_corner, 2)))
        y_list.append(np.full(per_corner, lbl, dtype=int))
    return np.vstack(X_list), np.concatenate(y_list)


def render() -> None:
    theme = get_theme()
    render_page_header(
        "Perceptron & Multilayer Perceptron (MLP) Lab",
        "Compare Rosenblatt's linear Perceptron against a non-linear Multilayer Perceptron on logic gates and 2D manifolds.",
        ["Topic 1: Perceptron", "Topic 2: Multilayer Perceptron"],
    )

    c1, c2, c3, c4 = st.columns(4)
    dataset_choice = c1.selectbox(
        "2D Benchmark Dataset",
        [
            "AND Gate (Linearly Separable)",
            "OR Gate (Linearly Separable)",
            "NAND Gate (Linearly Separable)",
            "XOR Gate (Non-Linear)",
            "Two Moons (Non-Linear Binary)",
            "Concentric Circles (Non-Linear Binary)",
        ],
        index=3,
        key="p_ds",
    )
    p_lr = c2.slider("Perceptron Learning Rate", 0.01, 0.5, 0.1, 0.01, key="p_lr")
    p_epochs = c3.slider("Epochs", 10, 150, 40, 5, key="p_epochs")
    mlp_hidden = c4.slider("MLP Hidden Neurons", 2, 32, 8, 2, key="p_mlp_h")

    if "Gate" in dataset_choice:
        X, y = _generate_gate_dataset(dataset_choice)
    else:
        df, tgt, _ = load_sample_dataset(dataset_choice)
        X = df[["x1", "x2"]].to_numpy(dtype=float)
        y = df[tgt].to_numpy(dtype=int)

    # Train Perceptron
    perc = Perceptron(n_features=2, learning_rate=p_lr, n_epochs=p_epochs)
    perc.fit(X, y)
    p_preds = perc.predict(X)
    p_metrics, _ = compute_metrics(y, p_preds, "classification")

    # Train MLP
    mlp = NumpyMLP(
        layer_dims=[2, mlp_hidden, mlp_hidden, 1],
        hidden_activation="tanh",
        output_activation="sigmoid",
        loss="bce",
        optimizer="adam",
        learning_rate=0.04,
    )
    mlp.fit(X, y, epochs=max(80, p_epochs * 2), batch_size=16)
    m_preds = mlp.predict(X)
    m_metrics, _ = compute_metrics(y, m_preds, "classification")

    render_kpi_row(
        [
            ("PERCEPTRON ACCURACY", f"{p_metrics['accuracy']:.2%}", f"Final Errors: {perc.history_['errors'][-1]}"),
            ("MLP ACCURACY", f"{m_metrics['accuracy']:.2%}", f"Arch: 2-{mlp_hidden}-{mlp_hidden}-1"),
            ("PERCEPTRON WEIGHTS", f"[{perc.weights[0]:.2f}, {perc.weights[1]:.2f}]", f"Bias: {perc.bias:.2f}"),
            ("SEPARABILITY VERDICT", "Linear" if p_metrics["accuracy"] > 0.94 else "Non-Linear", "MLP bends decision boundary"),
        ]
    )

    col_left, col_right = st.columns(2)
    with col_left:
        st.plotly_chart(
            plot_decision_boundary_2d(
                perc.predict, X, y, title=f"Single-Layer Perceptron ({p_metrics['accuracy']:.1%})", theme=theme
            ),
            use_container_width=True,
        )
    with col_right:
        st.plotly_chart(
            plot_decision_boundary_2d(
                mlp.predict, X, y, title=f"Multilayer Perceptron ({m_metrics['accuracy']:.1%})", theme=theme
            ),
            use_container_width=True,
        )

    c_err, c_net = st.columns(2)
    with c_err:
        fig_err = go.Figure()
        fig_err.add_trace(
            go.Scatter(
                x=perc.history_["epoch"],
                y=perc.history_["errors"],
                mode="lines+markers",
                name="Perceptron Misclassifications",
                line=dict(color="#F43F5E", width=2.5),
            )
        )
        fig_err.update_layout(
            template="plotly_white" if theme == "light" else "plotly_dark",
            height=360,
            title="Perceptron Epoch-by-Epoch Misclassifications",
            xaxis_title="Epoch",
            yaxis_title="Number of Errors",
        )
        st.plotly_chart(fig_err, use_container_width=True)

    with c_net:
        st.plotly_chart(
            build_network_graph(mlp.layer_dims, weights=mlp.weights, biases=mlp.biases, mode="architecture", theme=theme),
            use_container_width=True,
        )

    with st.expander("Inspect Perceptron Epoch Weight Table"):
        hist_df = pd.DataFrame(
            {
                "Epoch": perc.history_["epoch"],
                "Errors": perc.history_["errors"],
                "Accuracy": [round(a, 4) for a in perc.history_["accuracy"]],
                "w1": [round(float(w[0]), 4) for w in perc.history_["weights"]],
                "w2": [round(float(w[1]), 4) for w in perc.history_["weights"]],
                "Bias": [round(b, 4) for b in perc.history_["bias"]],
            }
        )
        st.dataframe(hist_df, use_container_width=True)
