"""Activation Function & ReLU Lab (UNIT V Topics 3 & 11)."""

from __future__ import annotations

import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import streamlit as st

from core.activations import (
    ACTIVATION_METADATA,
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
from core.numpy_nn import NumpyMLP
from modules.data_pipeline import load_sample_dataset, prepare_tabular_dataset
from utils.ui_components import get_theme, render_page_header


def render() -> None:
    theme = get_theme()
    plot_template = "plotly_white" if theme == "light" else "plotly_dark"

    render_page_header(
        "Activation Function & ReLU Lab",
        "Inspect Sigmoid, Tanh, ReLU, Leaky ReLU, and Softmax equations, derivatives, saturation zones, and Dying ReLU.",
        ["Topic 3: Activation Functions", "Topic 11: ReLU & Leaky ReLU"],
    )

    tab1, tab2, tab3 = st.tabs(
        ["📈 Curves, Derivatives & Math Probe", "🎯 Softmax Probability Calculator", "⚡ Dying ReLU vs Leaky ReLU Experiment"]
    )

    with tab1:
        c1, c2, c3 = st.columns([2, 1, 1])
        selected_acts = c1.multiselect(
            "Activations to Compare",
            ["Sigmoid", "Tanh", "ReLU", "Leaky ReLU"],
            default=["Sigmoid", "Tanh", "ReLU", "Leaky ReLU"],
            key="act_sel",
        )
        z_probe = c2.slider("Evaluate at z =", -6.0, 6.0, 1.5, 0.1, key="act_z")
        alpha = c3.slider("Leaky ReLU α", 0.01, 0.30, 0.05, 0.01, key="act_alpha")

        z = np.linspace(-6.0, 6.0, 400)
        fn_map = {
            "Sigmoid": (sigmoid, sigmoid_derivative, "#38BDF8"),
            "Tanh": (tanh, tanh_derivative, "#A855F7"),
            "ReLU": (relu, relu_derivative, "#10B981"),
            "Leaky ReLU": (lambda x: leaky_relu(x, alpha), lambda x: leaky_relu_derivative(x, alpha), "#F59E0B"),
        }

        fig = make_subplots(rows=1, cols=2, subplot_titles=("Activation Output f(z)", "Derivative f'(z) — Gradient Multiplier"))
        probe_rows = []
        for name in selected_acts:
            fn, dfn, color = fn_map[name]
            y_val = fn(z)
            dy_val = dfn(z)
            fig.add_trace(go.Scatter(x=z, y=y_val, mode="lines", name=f"{name} f(z)", line=dict(color=color, width=2.5)), row=1, col=1)
            fig.add_trace(go.Scatter(x=z, y=dy_val, mode="lines", name=f"{name} f'(z)", line=dict(color=color, width=2.5, dash="dot")), row=1, col=2)
            pz = np.array([z_probe])
            fz_p = float(fn(pz)[0])
            dfz_p = float(dfn(pz)[0])
            probe_rows.append(
                {
                    "Activation": name,
                    "Input z": z_probe,
                    "f(z)": round(fz_p, 6),
                    "f'(z)": round(dfz_p, 6),
                    "Gradient Health": "Saturated / Dead" if abs(dfz_p) < 0.03 else "Healthy Flow",
                }
            )

        fig.add_vline(x=z_probe, line_dash="dash", line_color="#94A3B8")
        fig.update_layout(template=plot_template, height=400, margin=dict(l=30, r=20, t=50, b=30))
        st.plotly_chart(fig, use_container_width=True)

        if probe_rows:
            st.markdown(f"##### Exact Mathematical Values at `z = {z_probe:.2f}`")
            st.dataframe(pd.DataFrame(probe_rows), use_container_width=True)

        st.markdown("##### Mathematical Reference Formulas")
        fcols = st.columns(2)
        for idx, key in enumerate(["sigmoid", "tanh", "relu", "leaky_relu"]):
            meta = ACTIVATION_METADATA[key]
            with fcols[idx % 2]:
                with st.container(border=True):
                    st.markdown(f"**{meta['name']}** | Range: `{meta['range']}`")
                    st.latex(meta["formula"])
                    st.latex(meta["derivative"])
                    st.caption(meta["use_case"])

    with tab2:
        st.subheader("Interactive Softmax Multiclass Probability Explorer")
        st.latex(ACTIVATION_METADATA["softmax"]["formula"])
        sc1, sc2, sc3, sc4 = st.columns(4)
        logits = np.array(
            [
                sc1.slider("Logit z₀ (Class A)", -5.0, 5.0, 2.2, 0.1, key="sm_0"),
                sc2.slider("Logit z₁ (Class B)", -5.0, 5.0, 0.8, 0.1, key="sm_1"),
                sc3.slider("Logit z₂ (Class C)", -5.0, 5.0, -0.5, 0.1, key="sm_2"),
                sc4.slider("Logit z₃ (Class D)", -5.0, 5.0, -1.8, 0.1, key="sm_3"),
            ]
        )
        temp = st.slider("Temperature T (controls confidence sharpness)", 0.2, 3.0, 1.0, 0.1, key="sm_temp")
        probs = softmax(logits / temp)
        classes = ["Class A", "Class B", "Class C", "Class D"]

        sm_df = pd.DataFrame(
            {"Class": classes, "Raw Logit": logits, "Scaled (z/T)": np.round(logits / temp, 3), "Probability": np.round(probs, 5)}
        )
        col_tbl, col_bar = st.columns([1, 1.3])
        col_tbl.dataframe(sm_df, use_container_width=True)
        col_tbl.metric("Sum of Probabilities", f"{np.sum(probs):.6f}")

        fig_sm = go.Figure(
            go.Bar(x=classes, y=probs, marker_color=["#38BDF8", "#8B5CF6", "#10B981", "#F59E0B"], text=[f"{p:.1%}" for p in probs], textposition="outside")
        )
        fig_sm.update_layout(template=plot_template, height=340, yaxis=dict(range=[0, 1.1], title="Softmax Probability"))
        col_bar.plotly_chart(fig_sm, use_container_width=True)

    with tab3:
        st.subheader("Dying ReLU vs Leaky ReLU Live Network Comparison")
        st.write(
            "When learning rate is high or initial biases are negative, standard ReLU neurons can get pushed into `z <= 0` "
            "for every training sample, outputting 0 with 0 gradient forever (**Dying ReLU**). Leaky ReLU preserves slope `α` for `z <= 0`."
        )
        rc1, rc2, rc3 = st.columns(3)
        lr_d = rc1.select_slider("Learning Rate", [0.01, 0.05, 0.1, 0.25], value=0.1, key="dr_lr")
        neg_bias = rc2.slider("Initial Negative Bias Shift", -3.0, 0.0, -1.2, 0.2, key="dr_bias")
        leaky_a = rc3.slider("Leaky ReLU Negative Slope α", 0.01, 0.25, 0.05, 0.01, key="dr_alpha")

        if st.button("Run ReLU vs Leaky ReLU Experiment", type="primary", key="dr_run"):
            df, tgt, _ = load_sample_dataset("Two Moons (Non-Linear Binary)")
            prep = prepare_tabular_dataset(df, ["x1", "x2"], tgt, scaling="standard", task_type="classification")
            X_tr, X_te, y_tr, y_te = prep["X_train"], prep["X_test"], prep["y_train"], prep["y_test"]

            results = {}
            for name, act in [("Standard ReLU", "relu"), ("Leaky ReLU", "leaky_relu")]:
                m = NumpyMLP(
                    layer_dims=[2, 24, 24, 1],
                    hidden_activation=act,
                    output_activation="sigmoid",
                    loss="bce",
                    optimizer="minibatch_sgd",
                    learning_rate=lr_d,
                    leaky_alpha=leaky_a,
                )
                for i in range(len(m.biases) - 1):
                    m.biases[i] = np.full_like(m.biases[i], neg_bias)
                hist = m.fit(X_tr, y_tr, X_te, y_te, epochs=60, batch_size=16)
                _, cache = m.forward(X_te, training=False)
                dead_counts = [float(np.mean(np.all(a <= 0.0, axis=0)) * 100.0) for a in cache["activations"][1:-1]]
                results[name] = {
                    "acc": hist["val_metric"][-1],
                    "dead_pct": float(np.mean(dead_counts)),
                    "hist": hist,
                }

            k1, k2, k3, k4 = st.columns(4)
            k1.metric("ReLU Val Accuracy", f"{results['Standard ReLU']['acc']:.2%}")
            k2.metric("ReLU Dead Neurons", f"{results['Standard ReLU']['dead_pct']:.1f}%")
            k3.metric("Leaky ReLU Val Accuracy", f"{results['Leaky ReLU']['acc']:.2%}")
            k4.metric("Leaky ReLU Dead Neurons", f"{results['Leaky ReLU']['dead_pct']:.1f}%")

            fig_dr = go.Figure()
            fig_dr.add_trace(go.Scatter(x=results["Standard ReLU"]["hist"]["epoch"], y=results["Standard ReLU"]["hist"]["val_metric"], name="Standard ReLU Val Acc", line=dict(color="#F43F5E", width=2.5)))
            fig_dr.add_trace(go.Scatter(x=results["Leaky ReLU"]["hist"]["epoch"], y=results["Leaky ReLU"]["hist"]["val_metric"], name="Leaky ReLU Val Acc", line=dict(color="#10B981", width=2.5)))
            fig_dr.update_layout(template=plot_template, height=340, title="Validation Accuracy Recovery with Leaky ReLU", xaxis_title="Epoch", yaxis_title="Accuracy")
            st.plotly_chart(fig_dr, use_container_width=True)
