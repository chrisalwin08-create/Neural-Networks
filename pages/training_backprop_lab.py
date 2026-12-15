"""Network Training, Gradient Descent, SGD & Error Backpropagation Lab (UNIT V Topics 4, 5, 6, 7)."""

from __future__ import annotations

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from core.numpy_nn import NumpyMLP
from utils.ui_components import ensure_active_dataset, get_theme, render_page_header
from visualizations.nn_visualizer import build_network_graph


def render() -> None:
    theme = get_theme()
    plot_template = "plotly_white" if theme == "light" else "plotly_dark"
    ds = ensure_active_dataset()

    render_page_header(
        "Training, Gradient Descent, SGD & Backpropagation Lab",
        "Trace exact forward values, chain-rule deltas, weight updates, and compare GD vs SGD vs Mini-Batch vs Adam.",
        ["Topic 4: Training", "Topic 5: GD", "Topic 6: SGD", "Topic 7: Backpropagation"],
    )

    tab_bp, tab_opt = st.tabs(["🔁 Error Backpropagation Math Lab", "⛰️ GD vs SGD vs Mini-Batch Optimization Lab"])

    with tab_bp:
        st.subheader("Step-by-Step Numerical Backpropagation Trace (2 → 2 → 1 MLP)")
        st.write("Modify inputs, target, activation, and learning rate, then step through exact forward & backward equations.")

        c1, c2, c3, c4, c5 = st.columns(5)
        x1 = c1.number_input("Input x₁", value=0.80, step=0.1, key="bp_x1")
        x2 = c2.number_input("Input x₂", value=-0.40, step=0.1, key="bp_x2")
        y_tgt = c3.selectbox("Target y", [0.0, 1.0], index=1, key="bp_y")
        act_bp = c4.selectbox("Hidden Activation", ["sigmoid", "tanh", "relu"], key="bp_act")
        lr_bp = c5.slider("Learning Rate η", 0.05, 1.0, 0.5, 0.05, key="bp_lr")

        if "bp_model" not in st.session_state or st.button("Reset Weights", key="bp_reset"):
            st.session_state["bp_model"] = NumpyMLP(
                layer_dims=[2, 2, 1],
                hidden_activation=act_bp,
                output_activation="sigmoid",
                loss="bce",
                optimizer="gd",
                learning_rate=lr_bp,
                random_state=7,
            )

        bp_net: NumpyMLP = st.session_state["bp_model"]
        bp_net.hidden_activation = act_bp
        bp_net.learning_rate = lr_bp

        if st.button("Apply 1 Backpropagation Update Step to Network", type="primary", key="bp_apply"):
            _, cache = bp_net.forward(np.array([[x1, x2]]), training=False)
            grads = bp_net.backward(np.array([[y_tgt]]), cache)
            bp_net.apply_gradients(grads)
            st.success("Weights updated by 1 gradient descent step!")

        trace = bp_net.step_by_step_trace(np.array([x1, x2]), np.array([y_tgt]))

        m1, m2, m3, m4 = st.columns(4)
        m1.metric("Prediction ŷ", f"{float(trace['y_pred'][0, 0]):.5f}")
        m2.metric("Target y", f"{y_tgt:.1f}")
        m3.metric("BCE Loss L", f"{trace['total_loss']:.5f}")
        m4.metric("Output Delta δ^(2)", f"{float(trace['deltas'][1][0, 0]):+.5f}")

        st.markdown("##### 1. Forward Pass Calculations")
        f_col1, f_col2 = st.columns(2)
        with f_col1:
            st.markdown("**Hidden Layer (L1)**")
            st.write("Pre-activation $z^{(1)} = W^{(1)T} x + b^{(1)}$:")
            st.dataframe(pd.DataFrame(trace["pre_activations"][0], columns=["h₁", "h₂"]), use_container_width=True)
            st.write(f"Activation $a^{(1)} = \\text{{{act_bp}}}(z^{(1)})$:")
            st.dataframe(pd.DataFrame(trace["activations"][1], columns=["a₁", "a₂"]), use_container_width=True)

        with f_col2:
            st.markdown("**Output Layer (L2)**")
            st.write("Pre-activation $z^{(2)} = W^{(2)T} a^{(1)} + b^{(2)}$:")
            st.dataframe(pd.DataFrame(trace["pre_activations"][1], columns=["z_out"]), use_container_width=True)
            st.write("Predicted probability $\\hat{y} = \\sigma(z^{(2)})$:")
            st.dataframe(pd.DataFrame(trace["y_pred"], columns=["y_hat"]), use_container_width=True)

        st.markdown("##### 2. Chain Rule Deltas & Exact Gradients")
        g_col1, g_col2 = st.columns(2)
        with g_col1:
            st.markdown("**Hidden Layer Gradients** ($\\delta^{(1)}$, $\\nabla W^{(1)}$)")
            st.latex(r"\delta^{(1)} = \big((W^{(2)})^T \delta^{(2)}\big) \odot f'(z^{(1)})")
            st.dataframe(pd.DataFrame(trace["deltas"][0], columns=["δ_h1", "δ_h2"]), use_container_width=True)
            st.dataframe(pd.DataFrame(trace["dW"][0], index=["x₁", "x₂"], columns=["dW[:,h₁]", "dW[:,h₂]"]), use_container_width=True)

        with g_col2:
            st.markdown("**Output Layer Gradients & Updated $W^{(2)}$**")
            st.latex(r"W_{\text{new}} = W_{\text{old}} - \eta \frac{\partial \mathcal{L}}{\partial W}")
            w2_df = pd.DataFrame(
                {
                    "W^(2) Before": trace["weights_before"][1].ravel(),
                    "dW^(2)": trace["dW"][1].ravel(),
                    "W^(2) After": trace["weights_after"][1].ravel(),
                },
                index=["h₁ → out", "h₂ → out"],
            )
            st.dataframe(w2_df, use_container_width=True)

        viz_view = st.radio("Inspect Graph", ["forward", "backward"], horizontal=True, key="bp_gmode")
        st.plotly_chart(
            build_network_graph(
                bp_net.layer_dims,
                weights=trace["weights_before"],
                biases=trace["biases_before"],
                activations=trace["activations"],
                grad_dW=trace["dW"],
                mode=viz_view,
                theme=theme,
            ),
            use_container_width=True,
        )

    with tab_opt:
        st.subheader("Gradient Descent vs Stochastic GD vs Mini-Batch SGD vs Adam")
        st.write(f"Running live optimizer benchmark on active dataset: **{ds['dataset_name']}**")

        oc1, oc2, oc3 = st.columns(3)
        opt_epochs = oc1.slider("Epochs", 15, 120, 45, 5, key="opt_epochs")
        opt_lr = oc2.select_slider("Learning Rate", [0.002, 0.005, 0.01, 0.03, 0.08], value=0.01, key="opt_lr")
        mb_size = oc3.selectbox("Mini-Batch Size", [8, 16, 32, 64], index=2, key="opt_mb")

        if st.button("Run Optimizer Comparison Race", type="primary", key="opt_run"):
            X_tr, X_te = ds["X_train"], ds["X_test"]
            y_tr, y_te = ds["y_train"], ds["y_test"]
            task = ds["task_type"]
            out_d = 1 if (task == "regression" or ds["num_classes"] <= 2) else ds["num_classes"]
            out_a = "linear" if task == "regression" else ("sigmoid" if out_d == 1 else "softmax")
            loss_n = "mse" if task == "regression" else ("bce" if out_d == 1 else "cce")

            opt_configs = [
                ("Batch GD (B = N)", "gd", len(X_tr), "#38BDF8"),
                ("Pure SGD (B = 1)", "sgd", 1, "#F43F5E"),
                (f"Mini-Batch SGD (B = {mb_size})", "minibatch_sgd", mb_size, "#F59E0B"),
                ("SGD + Momentum", "momentum", mb_size, "#A855F7"),
                ("Adam", "adam", mb_size, "#10B981"),
            ]

            race_rows = []
            fig_loss = go.Figure()
            fig_val = go.Figure()

            for label, opt_key, bsz, color in opt_configs:
                net = NumpyMLP(
                    layer_dims=[ds["num_features"], 24, 12, out_d],
                    hidden_activation="relu",
                    output_activation=out_a,
                    loss=loss_n,
                    optimizer=opt_key,
                    learning_rate=opt_lr,
                    random_state=42,
                )
                hist = net.fit(X_tr, y_tr, X_te, y_te, epochs=opt_epochs, batch_size=bsz)
                fig_loss.add_trace(go.Scatter(x=hist["epoch"], y=hist["train_loss"], mode="lines", name=label, line=dict(color=color, width=2.2)))
                fig_val.add_trace(go.Scatter(x=hist["epoch"], y=hist["val_metric"], mode="lines", name=label, line=dict(color=color, width=2.2)))
                race_rows.append(
                    {
                        "Optimizer": label,
                        "Batch Size": bsz,
                        "Final Train Loss": round(hist["train_loss"][-1], 5),
                        "Final Val Loss": round(hist["val_loss"][-1], 5),
                        "Final Val Metric": round(hist["val_metric"][-1], 4),
                        "Time (sec)": round(hist["elapsed_sec"][-1], 4),
                    }
                )

            st.dataframe(pd.DataFrame(race_rows), use_container_width=True)
            g1, g2 = st.columns(2)
            fig_loss.update_layout(template=plot_template, height=370, title="Training Loss Convergence", xaxis_title="Epoch", yaxis_title="Loss")
            fig_val.update_layout(
                template=plot_template,
                height=370,
                title="Validation Metric (" + ("MSE" if task == "regression" else "Accuracy") + ")",
                xaxis_title="Epoch",
                yaxis_title="Metric",
            )
            g1.plotly_chart(fig_loss, use_container_width=True)
            g2.plotly_chart(fig_val, use_container_width=True)
