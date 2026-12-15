"""Shallow vs Deep Networks, Unit Saturation & Vanishing Gradient Lab (UNIT V Topics 8, 9, 10)."""

from __future__ import annotations

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from core.losses import compute_metrics
from core.numpy_nn import NumpyMLP
from modules.data_pipeline import load_sample_dataset, prepare_tabular_dataset
from utils.ui_components import ensure_active_dataset, get_theme, render_page_header
from visualizations.nn_visualizer import plot_decision_boundary_2d


def render() -> None:
    theme = get_theme()
    plot_template = "plotly_white" if theme == "light" else "plotly_dark"
    ds = ensure_active_dataset()

    render_page_header(
        "Shallow vs Deep Networks, Unit Saturation & Vanishing Gradient Lab",
        "Measure layer-wise gradient magnitudes across depth, inspect neuron saturation, and compare shallow vs deep capacity.",
        ["Topic 8: Shallow vs Deep", "Topic 9: Unit Saturation", "Topic 10: Vanishing Gradient"],
    )

    tab_vg, tab_sat, tab_sd = st.tabs(
        ["📉 Vanishing Gradient Lab", "🔥 Unit Saturation Lab", "🏛️ Shallow vs Deep Networks"]
    )

    with tab_vg:
        st.subheader("Layer-Wise Gradient Magnitude Experiment (Sigmoid vs Tanh vs ReLU)")
        st.write(
            "Adjust network depth and inspect the actual L2 gradient norm $\\|\\nabla W^{(l)}\\|_2$ at every layer "
            "from Layer 1 (closest to input) to Layer L (output)."
        )

        vc1, vc2, vc3, vc4 = st.columns(4)
        depth = vc1.slider("Number of Hidden Layers", 2, 12, 7, key="vg_depth")
        width = vc2.slider("Neurons per Hidden Layer", 8, 48, 20, 4, key="vg_width")
        vg_init = vc3.selectbox("Weight Init", ["xavier", "he", "small"], key="vg_init")
        vg_bn = vc4.checkbox("Apply BatchNorm", value=False, key="vg_bn")

        if st.button("Measure Layer-Wise Gradients", type="primary", key="vg_run"):
            X_tr, y_tr = ds["X_train"][:64], ds["y_train"][:64]
            task = ds["task_type"]
            out_d = 1 if (task == "regression" or ds["num_classes"] <= 2) else ds["num_classes"]
            out_a = "linear" if task == "regression" else ("sigmoid" if out_d == 1 else "softmax")
            loss_n = "mse" if task == "regression" else ("bce" if out_d == 1 else "cce")
            dims = [ds["num_features"]] + [width] * depth + [out_d]

            acts_to_test = [
                ("Sigmoid", "sigmoid", "#F43F5E"),
                ("Tanh", "tanh", "#F59E0B"),
                ("ReLU", "relu", "#10B981"),
                ("Leaky ReLU", "leaky_relu", "#38BDF8"),
            ]

            fig_vg = go.Figure()
            summary_rows = []
            for label, act_key, color in acts_to_test:
                net = NumpyMLP(
                    layer_dims=dims,
                    hidden_activation=act_key,
                    output_activation=out_a,
                    loss=loss_n,
                    weight_init=vg_init,
                    use_batchnorm=vg_bn,
                    random_state=42,
                )
                # Run 3 training steps to capture realistic active gradients
                hist = net.fit(X_tr, y_tr, epochs=3, batch_size=32)
                norms = hist["grad_norms"][-1]
                layer_labels = [f"L{i+1}" for i in range(len(norms))]
                fig_vg.add_trace(
                    go.Scatter(
                        x=layer_labels,
                        y=norms,
                        mode="lines+markers",
                        name=label,
                        line=dict(color=color, width=2.8),
                        marker=dict(size=8),
                    )
                )
                ratio = norms[0] / max(norms[-1], 1e-12)
                summary_rows.append(
                    {
                        "Activation": label,
                        "Layer 1 ||dW||": f"{norms[0]:.3e}",
                        f"Layer {len(norms)} ||dW||": f"{norms[-1]:.3e}",
                        "L1 / Output Ratio": f"{ratio:.3e}",
                        "Diagnosis": "Vanishing Gradient!" if ratio < 1e-2 else "Healthy Flow",
                    }
                )

            fig_vg.update_layout(
                template=plot_template,
                height=400,
                title=f"Gradient L2 Norm Across {depth + 1} Weight Layers (Log Scale)",
                xaxis_title="Layer Index (L1 = Input Side → Last = Output)",
                yaxis_title="||∇W||₂ (Log Scale)",
                yaxis_type="log",
            )
            st.plotly_chart(fig_vg, use_container_width=True)
            st.dataframe(pd.DataFrame(summary_rows), use_container_width=True)

    with tab_sat:
        st.subheader("Unit Saturation & Derivative Collapse Inspector")
        st.write(
            "When pre-activations $|z|$ grow large (e.g., from oversized weights), bounded activations like Sigmoid "
            "and Tanh enter flat saturation tails where derivative $f'(z) \\approx 0$, blocking learning."
        )

        sc1, sc2, sc3 = st.columns(3)
        sat_act = sc1.selectbox("Activation Function", ["sigmoid", "tanh", "relu"], key="sat_act")
        sat_init = sc2.selectbox("Weight Scale", ["large", "xavier", "he", "small"], key="sat_init")
        sat_depth = sc3.slider("Hidden Layers", 2, 6, 4, key="sat_depth")

        if st.button("Inspect Neuron Saturation", type="primary", key="sat_run"):
            X_sample = ds["X_train"][:100]
            net = NumpyMLP(
                layer_dims=[ds["num_features"]] + [32] * sat_depth + [1],
                hidden_activation=sat_act,
                output_activation="sigmoid",
                loss="bce",
                weight_init=sat_init,
                random_state=42,
            )
            _, cache = net.forward(X_sample, training=False)

            all_z = np.concatenate([z.ravel() for z in cache["post_bn_pre_acts"][:-1]])
            all_derivs = np.concatenate([net._apply_activation_deriv(z, sat_act).ravel() for z in cache["post_bn_pre_acts"][:-1]])
            sat_pct = float(np.mean(np.abs(all_derivs) < 0.02) * 100.0)

            k1, k2, k3 = st.columns(3)
            k1.metric("Mean |Pre-Activation z|", f"{np.mean(np.abs(all_z)):.3f}")
            k2.metric("Mean |Derivative f'(z)|", f"{np.mean(np.abs(all_derivs)):.4f}")
            k3.metric("Saturated/Zero-Grad Units", f"{sat_pct:.1f}%")

            c_h1, c_h2 = st.columns(2)
            fig_z = go.Figure(go.Histogram(x=all_z, nbinsx=40, marker_color="#38BDF8"))
            fig_z.update_layout(template=plot_template, height=340, title="Pre-Activation Distribution (z)", xaxis_title="z")
            c_h1.plotly_chart(fig_z, use_container_width=True)

            fig_df = go.Figure(go.Histogram(x=all_derivs, nbinsx=30, marker_color="#A855F7"))
            fig_df.update_layout(template=plot_template, height=340, title="Local Derivative Distribution f'(z)", xaxis_title="f'(z)")
            c_h2.plotly_chart(fig_df, use_container_width=True)

    with tab_sd:
        st.subheader("Shallow Wide Network vs Deep Hierarchical Network")
        sd_ds = st.selectbox(
            "Comparison Dataset",
            ["3-Class Spiral (Deep Non-Linear)", "Concentric Circles (Non-Linear Binary)", "Two Moons (Non-Linear Binary)"],
            key="sd_ds",
        )
        sd_c1, sd_c2, sd_c3 = st.columns(3)
        shallow_w = sd_c1.slider("Shallow Width (1 Hidden Layer)", 8, 96, 48, 8, key="sd_sw")
        deep_w = sd_c2.slider("Deep Width (4 Hidden Layers)", 6, 32, 16, 2, key="sd_dw")
        sd_epochs = sd_c3.slider("Training Epochs", 40, 200, 100, 20, key="sd_ep")

        if st.button("Compare Shallow vs Deep Networks", type="primary", key="sd_run"):
            df_s, tgt_s, _ = load_sample_dataset(sd_ds)
            prep = prepare_tabular_dataset(df_s, ["x1", "x2"], tgt_s, scaling="standard", task_type="classification")
            X_tr, X_te, y_tr, y_te = prep["X_train"], prep["X_test"], prep["y_train"], prep["y_test"]
            n_cls = prep["num_classes"]
            out_d = 1 if n_cls <= 2 else n_cls
            out_a = "sigmoid" if out_d == 1 else "softmax"
            loss_n = "bce" if out_d == 1 else "cce"

            shallow_net = NumpyMLP(
                layer_dims=[2, shallow_w, out_d],
                hidden_activation="relu",
                output_activation=out_a,
                loss=loss_n,
                optimizer="adam",
                learning_rate=0.015,
            )
            deep_net = NumpyMLP(
                layer_dims=[2, deep_w, deep_w, deep_w, deep_w, out_d],
                hidden_activation="relu",
                output_activation=out_a,
                loss=loss_n,
                optimizer="adam",
                learning_rate=0.015,
            )

            h_sh = shallow_net.fit(X_tr, y_tr, X_te, y_te, epochs=sd_epochs, batch_size=24)
            h_dp = deep_net.fit(X_tr, y_tr, X_te, y_te, epochs=sd_epochs, batch_size=24)
            m_sh, _ = compute_metrics(y_te, shallow_net.predict(X_te), "classification")
            m_dp, _ = compute_metrics(y_te, deep_net.predict(X_te), "classification")

            comp_df = pd.DataFrame(
                [
                    {
                        "Architecture": f"Shallow [2, {shallow_w}, {out_d}]",
                        "Hidden Layers": 1,
                        "Total Params": shallow_net.count_parameters(),
                        "Test Accuracy": f"{m_sh['accuracy']:.2%}",
                        "Final Train Loss": round(h_sh["train_loss"][-1], 4),
                        "Final Val Loss": round(h_sh["val_loss"][-1], 4),
                    },
                    {
                        "Architecture": f"Deep [2, {deep_w}x4, {out_d}]",
                        "Hidden Layers": 4,
                        "Total Params": deep_net.count_parameters(),
                        "Test Accuracy": f"{m_dp['accuracy']:.2%}",
                        "Final Train Loss": round(h_dp["train_loss"][-1], 4),
                        "Final Val Loss": round(h_dp["val_loss"][-1], 4),
                    },
                ]
            )
            st.dataframe(comp_df, use_container_width=True)

            X_all = np.vstack([X_tr, X_te])
            y_all = np.concatenate([y_tr, y_te])
            b1, b2 = st.columns(2)
            with b1:
                st.plotly_chart(
                    plot_decision_boundary_2d(shallow_net.predict, X_all, y_all, f"Shallow Boundary ({m_sh['accuracy']:.1%})", theme),
                    use_container_width=True,
                    key="sd_shallow_db",
                )
            with b2:
                st.plotly_chart(
                    plot_decision_boundary_2d(deep_net.predict, X_all, y_all, f"Deep Boundary ({m_dp['accuracy']:.1%})", theme),
                    use_container_width=True,
                    key="sd_deep_db",
                )
