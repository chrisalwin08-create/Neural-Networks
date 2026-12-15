"""Batch Normalization, L1/L2 Regularization & Dropout Lab (UNIT V Topics 13, 14, 15)."""

from __future__ import annotations

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from core.losses import compute_metrics
from core.numpy_nn import NumpyMLP
from modules.data_pipeline import load_sample_dataset, prepare_tabular_dataset
from utils.ui_components import ensure_active_dataset, get_theme, render_page_header
from visualizations.nn_visualizer import build_network_graph, plot_decision_boundary_2d


def render() -> None:
    theme = get_theme()
    plot_template = "plotly_white" if theme == "light" else "plotly_dark"
    ds = ensure_active_dataset()

    render_page_header(
        "Batch Normalization, Regularization (L1/L2) & Dropout Lab",
        "Experiment interactively with BatchNorm statistics, L1 sparsity vs L2 weight decay, and stochastic Dropout masks.",
        ["Topic 13: BatchNorm", "Topic 14: L1 & L2", "Topic 15: Dropout"],
    )

    tab_bn, tab_reg, tab_drop = st.tabs(
        ["⚖️ Batch Normalization Lab", "🧲 L1 / L2 Regularization Lab", "🎲 Dropout Lab"]
    )

    X_tr, X_te = ds["X_train"], ds["X_test"]
    y_tr, y_te = ds["y_train"], ds["y_test"]
    task = ds["task_type"]
    out_d = 1 if (task == "regression" or ds["num_classes"] <= 2) else ds["num_classes"]
    out_a = "linear" if task == "regression" else ("sigmoid" if out_d == 1 else "softmax")
    loss_n = "mse" if task == "regression" else ("bce" if out_d == 1 else "cce")

    with tab_bn:
        st.subheader("Batch Normalization: Before vs After Normalization & Convergence Speedup")
        st.latex(r"\hat{z}_i = \frac{z_i - \mu_B}{\sqrt{\sigma_B^2 + \epsilon}}, \quad y_i = \gamma \hat{z}_i + \beta")

        bc1, bc2, bc3 = st.columns(3)
        bn_lr = bc1.select_slider("Learning Rate", [0.005, 0.01, 0.03, 0.08], value=0.03, key="bn_lr")
        bn_ep = bc2.slider("Epochs", 20, 100, 50, 10, key="bn_ep")
        bn_act = bc3.selectbox("Hidden Activation", ["sigmoid", "tanh", "relu"], index=0, key="bn_act")

        if st.button("Run BatchNorm Comparison Experiment", type="primary", key="bn_run"):
            net_no = NumpyMLP(
                layer_dims=[ds["num_features"], 32, 24, 16, out_d],
                hidden_activation=bn_act,
                output_activation=out_a,
                loss=loss_n,
                optimizer="minibatch_sgd",
                learning_rate=bn_lr,
                use_batchnorm=False,
            )
            net_bn = NumpyMLP(
                layer_dims=[ds["num_features"], 32, 24, 16, out_d],
                hidden_activation=bn_act,
                output_activation=out_a,
                loss=loss_n,
                optimizer="minibatch_sgd",
                learning_rate=bn_lr,
                use_batchnorm=True,
            )
            h_no = net_no.fit(X_tr, y_tr, X_te, y_te, epochs=bn_ep, batch_size=32)
            h_bn = net_bn.fit(X_tr, y_tr, X_te, y_te, epochs=bn_ep, batch_size=32)

            # Inspect Layer 1 BatchNorm forward stats on a training batch
            _, bn_cache = net_bn.forward(X_tr[:64], training=True)
            layer1_bn = bn_cache["bn_caches"][0]

            k1, k2, k3, k4 = st.columns(4)
            k1.metric("Without BN Val Loss", f"{h_no['val_loss'][-1]:.4f}")
            k2.metric("With BN Val Loss", f"{h_bn['val_loss'][-1]:.4f}")
            k3.metric("Without BN Val Metric", f"{h_no['val_metric'][-1]:.4f}")
            k4.metric("With BN Val Metric", f"{h_bn['val_metric'][-1]:.4f}")

            c_g1, c_g2 = st.columns(2)
            with c_g1:
                fig_conv = go.Figure()
                fig_conv.add_trace(go.Scatter(x=h_no["epoch"], y=h_no["val_loss"], name="Without BatchNorm", line=dict(color="#F43F5E", width=2.5)))
                fig_conv.add_trace(go.Scatter(x=h_bn["epoch"], y=h_bn["val_loss"], name="With BatchNorm", line=dict(color="#10B981", width=2.5)))
                fig_conv.update_layout(template=plot_template, height=350, title="Validation Loss: Without BN vs With BN", xaxis_title="Epoch", yaxis_title="Val Loss")
                st.plotly_chart(fig_conv, use_container_width=True)

            with c_g2:
                fig_hist = go.Figure()
                fig_hist.add_trace(go.Histogram(x=layer1_bn["Z_raw"].ravel(), name="Before BN (Z_raw)", opacity=0.6, marker_color="#F59E0B"))
                fig_hist.add_trace(go.Histogram(x=layer1_bn["Z_out"].ravel(), name="After BN (γẐ+β)", opacity=0.65, marker_color="#38BDF8"))
                fig_hist.update_layout(template=plot_template, barmode="overlay", height=350, title="Layer 1 Pre-Activation Distribution: Before vs After BN")
                st.plotly_chart(fig_hist, use_container_width=True)

            st.markdown("##### Layer 1 BatchNorm Parameters (First 8 Neurons)")
            bn_tbl = pd.DataFrame(
                {
                    "Neuron": [f"h{i+1}" for i in range(min(8, layer1_bn["mean"].shape[1]))],
                    "Batch Mean (μ_B)": np.round(layer1_bn["mean"][0, :8], 4),
                    "Batch Variance (σ²_B)": np.round(layer1_bn["var"][0, :8], 4),
                    "Learned Scale (γ)": np.round(net_bn.gamma[0][0, :8], 4),
                    "Learned Shift (β)": np.round(net_bn.beta[0][0, :8], 4),
                }
            )
            st.dataframe(bn_tbl, use_container_width=True)

    with tab_reg:
        st.subheader("L1 (Lasso) vs L2 (Ridge) Regularization Experiment")
        rc1, rc2, rc3 = st.columns(3)
        reg_lam = rc1.select_slider("Regularization Strength λ", [0.0005, 0.002, 0.005, 0.01, 0.03, 0.08], value=0.01, key="reg_lam")
        reg_ep = rc2.slider("Epochs", 30, 150, 80, 10, key="reg_ep")
        reg_ds_mode = rc3.selectbox("Dataset", [f"Active ({ds['dataset_name'][:18]})", "Two Moons (2D Boundary)"], key="reg_dsm")

        if st.button("Compare None vs L1 vs L2 Regularization", type="primary", key="reg_run"):
            if reg_ds_mode.startswith("Two Moons"):
                df_m, tgt_m, _ = load_sample_dataset("Two Moons (Non-Linear Binary)")
                prep = prepare_tabular_dataset(df_m, ["x1", "x2"], tgt_m, scaling="standard", task_type="classification")
                rx_tr, rx_te, ry_tr, ry_te = prep["X_train"], prep["X_test"], prep["y_train"], prep["y_test"]
                r_in, r_out, r_oa, r_loss = 2, 1, "sigmoid", "bce"
                is_2d = True
            else:
                rx_tr, rx_te, ry_tr, ry_te = X_tr, X_te, y_tr, y_te
                r_in, r_out, r_oa, r_loss = ds["num_features"], out_d, out_a, loss_n
                is_2d = ds["num_features"] == 2 and task == "classification"

            configs = [
                ("No Regularization (λ=0)", 0.0, 0.0, "#F43F5E"),
                (f"L1 Lasso (λ={reg_lam})", reg_lam, 0.0, "#F59E0B"),
                (f"L2 Ridge (λ={reg_lam})", 0.0, reg_lam, "#10B981"),
            ]

            reg_rows = []
            fig_w = go.Figure()
            fig_l = go.Figure()
            models_trained = []

            for label, l1_v, l2_v, color in configs:
                net = NumpyMLP(
                    layer_dims=[r_in, 32, 24, r_out],
                    hidden_activation="relu",
                    output_activation=r_oa,
                    loss=r_loss,
                    optimizer="adam",
                    learning_rate=0.01,
                    l1_lambda=l1_v,
                    l2_lambda=l2_v,
                )
                hist = net.fit(rx_tr, ry_tr, rx_te, ry_te, epochs=reg_ep, batch_size=24)
                all_w = np.concatenate([w.ravel() for w in net.weights])
                near_zero_pct = float(np.mean(np.abs(all_w) < 0.01) * 100.0)
                reg_rows.append(
                    {
                        "Method": label,
                        "Train Metric": round(hist["train_metric"][-1], 4),
                        "Val Metric": round(hist["val_metric"][-1], 4),
                        "Train-Val Gap": round(abs(hist["train_metric"][-1] - hist["val_metric"][-1]), 4),
                        "Weight L2 Norm": round(float(np.linalg.norm(all_w)), 3),
                        "Near-Zero Weights (<0.01)": f"{near_zero_pct:.1f}%",
                    }
                )
                fig_w.add_trace(go.Histogram(x=all_w, name=label, opacity=0.55, marker_color=color))
                fig_l.add_trace(go.Scatter(x=hist["epoch"], y=hist["val_loss"], name=label, line=dict(color=color, width=2.3)))
                models_trained.append((label, net))

            st.dataframe(pd.DataFrame(reg_rows), use_container_width=True)
            c1, c2 = st.columns(2)
            fig_l.update_layout(template=plot_template, height=340, title="Validation Loss Comparison", xaxis_title="Epoch", yaxis_title="Val Loss")
            fig_w.update_layout(template=plot_template, barmode="overlay", height=340, title="Learned Weight Distribution (L1 Sparsity vs L2 Shrinkage)", xaxis_title="Weight Value")
            c1.plotly_chart(fig_l, use_container_width=True)
            c2.plotly_chart(fig_w, use_container_width=True)

            if is_2d:
                bcols = st.columns(3)
                X_all = np.vstack([rx_tr, rx_te])
                y_all = np.concatenate([ry_tr, ry_te])
                for idx, (col, (lbl, m_obj)) in enumerate(zip(bcols, models_trained)):
                    with col:
                        st.plotly_chart(
                            plot_decision_boundary_2d(m_obj.predict, X_all, y_all, lbl, theme),
                            use_container_width=True,
                            key=f"reg_db_{idx}",
                        )

    with tab_drop:
        st.subheader("Dropout Lab: Stochastic Training Masks vs Deterministic Inference")
        dc1, dc2 = st.columns(2)
        drop_p = dc1.slider("Dropout Rate p (fraction disabled during training)", 0.1, 0.7, 0.4, 0.05, key="drop_p")
        drop_ep = dc2.slider("Epochs", 30, 150, 70, 10, key="drop_ep")

        if st.button("Run Dropout vs Standard Training Experiment", type="primary", key="drop_run"):
            net_base = NumpyMLP(
                layer_dims=[ds["num_features"], 32, 24, out_d],
                hidden_activation="relu",
                output_activation=out_a,
                loss=loss_n,
                optimizer="adam",
                learning_rate=0.008,
                dropout_rate=0.0,
            )
            net_drop = NumpyMLP(
                layer_dims=[ds["num_features"], 32, 24, out_d],
                hidden_activation="relu",
                output_activation=out_a,
                loss=loss_n,
                optimizer="adam",
                learning_rate=0.008,
                dropout_rate=drop_p,
            )
            h_base = net_base.fit(X_tr, y_tr, X_te, y_te, epochs=drop_ep, batch_size=24)
            h_drop = net_drop.fit(X_tr, y_tr, X_te, y_te, epochs=drop_ep, batch_size=24)

            # Demonstrate training mask vs deterministic inference
            _, tr_cache = net_drop.forward(X_tr[:1], training=True)
            inf_out_1, inf_cache = net_drop.forward(X_te[:5], training=False)
            inf_out_2, _ = net_drop.forward(X_te[:5], training=False)
            deterministic_ok = bool(np.allclose(inf_out_1, inf_out_2))
            masked_pct = float(
                np.mean([np.mean(m == 0.0) * 100.0 for m in tr_cache["dropout_masks"] if m is not None])
            )

            k1, k2, k3, k4 = st.columns(4)
            k1.metric("No-Dropout Train vs Val Gap", f"{abs(h_base['train_metric'][-1] - h_base['val_metric'][-1]):.4f}")
            k2.metric(f"Dropout (p={drop_p}) Gap", f"{abs(h_drop['train_metric'][-1] - h_drop['val_metric'][-1]):.4f}")
            k3.metric("Neurons Masked (Train Sample)", f"{masked_pct:.1f}%")
            k4.metric("Inference Deterministic?", "YES (Dropout OFF)" if deterministic_ok else "NO")

            fig_dp = go.Figure()
            fig_dp.add_trace(go.Scatter(x=h_base["epoch"], y=h_base["train_loss"], name="No Dropout - Train", line=dict(color="#F43F5E", dash="dot")))
            fig_dp.add_trace(go.Scatter(x=h_base["epoch"], y=h_base["val_loss"], name="No Dropout - Val", line=dict(color="#F43F5E", width=2.5)))
            fig_dp.add_trace(go.Scatter(x=h_drop["epoch"], y=h_drop["train_loss"], name=f"Dropout ({drop_p}) - Train", line=dict(color="#10B981", dash="dot")))
            fig_dp.add_trace(go.Scatter(x=h_drop["epoch"], y=h_drop["val_loss"], name=f"Dropout ({drop_p}) - Val", line=dict(color="#10B981", width=2.5)))
            fig_dp.update_layout(template=plot_template, height=360, title="Train vs Validation Loss With and Without Dropout", xaxis_title="Epoch", yaxis_title="Loss")
            st.plotly_chart(fig_dp, use_container_width=True)

            st.markdown("##### Live Visualization of Randomly Disabled Neurons During Training Step")
            st.plotly_chart(
                build_network_graph(
                    layer_dims=net_drop.layer_dims,
                    weights=net_drop.weights,
                    biases=net_drop.biases,
                    activations=tr_cache["activations"],
                    dropout_masks=tr_cache["dropout_masks"],
                    mode="dropout",
                    theme=theme,
                ),
                use_container_width=True,
            )
