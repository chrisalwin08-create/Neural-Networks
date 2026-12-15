"""Model Comparison & Benchmarking Page."""

from __future__ import annotations

import time
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from core.losses import compute_metrics
from core.numpy_nn import NumpyMLP, Perceptron
from core.tf_engine import build_and_train_tf_mlp, get_tf_status
from utils.ui_components import ensure_active_dataset, get_theme, render_page_header
from visualizations.nn_visualizer import plot_confusion_matrix


def render() -> None:
    theme = get_theme()
    plot_template = "plotly_white" if theme == "light" else "plotly_dark"
    ds = ensure_active_dataset()
    tf_info = get_tf_status()

    render_page_header(
        "Model Comparison & Benchmarking Suite",
        f"Benchmark Perceptron, Shallow MLP, Deep Regularized MLP, and TensorFlow/Keras on {ds['dataset_name']}.",
        ["Classification & Regression Metrics", "Training Time & Params", "Confusion Matrices"],
    )

    c1, c2 = st.columns(2)
    epochs = c1.slider("Benchmark Epochs", 20, 150, 60, 10, key="mc_ep")
    include_tf = c2.checkbox("Include TensorFlow / Keras Engine", value=tf_info["available"], disabled=not tf_info["available"], key="mc_tf")

    if st.button("Run Multi-Model Benchmark", type="primary", use_container_width=True, key="mc_run"):
        X_tr, X_te = ds["X_train"], ds["X_test"]
        y_tr, y_te = ds["y_train"], ds["y_test"]
        task = ds["task_type"]
        n_feat = ds["num_features"]
        n_cls = ds["num_classes"]
        out_d = 1 if (task == "regression" or n_cls <= 2) else n_cls
        out_a = "linear" if task == "regression" else ("sigmoid" if out_d == 1 else "softmax")
        loss_n = "mse" if task == "regression" else ("bce" if out_d == 1 else "cce")

        runs = []

        # 1. Perceptron (for binary classification)
        if task == "classification" and n_cls == 2:
            t0 = time.perf_counter()
            perc = Perceptron(n_features=n_feat, learning_rate=0.05, n_epochs=epochs)
            perc.fit(X_tr, y_tr)
            el = time.perf_counter() - t0
            preds = perc.predict(X_te)
            m, cm = compute_metrics(y_te, preds, "classification")
            runs.append(
                {
                    "Model": "Perceptron (NumPy)",
                    "Engine": "NumPy",
                    "Params": perc.count_parameters(),
                    "Train Time (s)": round(el, 4),
                    "Train Loss": np.nan,
                    "Val Loss": np.nan,
                    **m,
                    "cm": cm,
                    "history": None,
                }
            )

        # 2. Shallow NumPy MLP
        sh_mlp = NumpyMLP(
            layer_dims=[n_feat, 16, out_d],
            hidden_activation="tanh",
            output_activation=out_a,
            loss=loss_n,
            optimizer="minibatch_sgd",
            learning_rate=0.02,
        )
        h_sh = sh_mlp.fit(X_tr, y_tr, X_te, y_te, epochs=epochs, batch_size=32)
        m_sh, cm_sh = compute_metrics(y_te, sh_mlp.predict(X_te), task)
        runs.append(
            {
                "Model": "Shallow MLP [16] (NumPy)",
                "Engine": "NumPy",
                "Params": sh_mlp.count_parameters(),
                "Train Time (s)": round(h_sh["elapsed_sec"][-1], 4),
                "Train Loss": round(h_sh["train_loss"][-1], 5),
                "Val Loss": round(h_sh["val_loss"][-1], 5),
                **m_sh,
                "cm": cm_sh,
                "history": h_sh,
            }
        )

        # 3. Deep Regularized NumPy MLP (ReLU + BatchNorm + Dropout + L2 + Adam)
        dp_mlp = NumpyMLP(
            layer_dims=[n_feat, 48, 24, 12, out_d],
            hidden_activation="relu",
            output_activation=out_a,
            loss=loss_n,
            optimizer="adam",
            learning_rate=0.008,
            l2_lambda=0.002,
            dropout_rate=0.15,
            use_batchnorm=True,
        )
        h_dp = dp_mlp.fit(X_tr, y_tr, X_te, y_te, epochs=epochs, batch_size=32)
        m_dp, cm_dp = compute_metrics(y_te, dp_mlp.predict(X_te), task)
        runs.append(
            {
                "Model": "Deep BN+Drop MLP [48,24,12] (NumPy)",
                "Engine": "NumPy",
                "Params": dp_mlp.count_parameters(),
                "Train Time (s)": round(h_dp["elapsed_sec"][-1], 4),
                "Train Loss": round(h_dp["train_loss"][-1], 5),
                "Val Loss": round(h_dp["val_loss"][-1], 5),
                **m_dp,
                "cm": cm_dp,
                "history": h_dp,
            }
        )

        # 4. TensorFlow / Keras Engine
        if include_tf and tf_info["available"]:
            tf_res = build_and_train_tf_mlp(
                X_tr,
                y_tr,
                X_te,
                y_te,
                hidden_layers=[48, 24, 12],
                hidden_activation="relu",
                output_activation=out_a,
                task_type=task,
                num_classes=n_cls,
                optimizer="adam",
                learning_rate=0.005,
                epochs=epochs,
                batch_size=32,
                dropout_rate=0.15,
                use_batchnorm=True,
                l2_lambda=0.002,
                early_stopping=False,
            )
            m_tf, cm_tf = compute_metrics(y_te, tf_res["y_pred"], task)
            runs.append(
                {
                    "Model": "Keras DNN [48,24,12] (TensorFlow)",
                    "Engine": "TensorFlow",
                    "Params": tf_res["params"],
                    "Train Time (s)": round(tf_res["train_time"], 4),
                    "Train Loss": round(tf_res["history"]["train_loss"][-1], 5),
                    "Val Loss": round(tf_res["history"]["val_loss"][-1], 5),
                    **m_tf,
                    "cm": cm_tf,
                    "history": tf_res["history"],
                }
            )

        st.session_state["mc_runs"] = {"runs": runs, "task": task}

    mc_state = st.session_state.get("mc_runs")
    if not mc_state:
        st.info("Click **Run Multi-Model Benchmark** to evaluate all supported models on your active dataset.")
        return

    runs = mc_state["runs"]
    task = mc_state["task"]
    table_rows = [{k: v for k, v in r.items() if k not in ("cm", "history")} for r in runs]
    df_cmp = pd.DataFrame(table_rows)

    st.markdown("### Benchmark Metrics Table")
    st.dataframe(df_cmp, use_container_width=True)

    c_ch1, c_ch2 = st.columns(2)
    with c_ch1:
        if task == "regression":
            fig_m = px.bar(df_cmp, x="Model", y=["r2", "rmse", "mae"], barmode="group", title="Regression Metrics Comparison")
        else:
            fig_m = px.bar(df_cmp, x="Model", y=["accuracy", "precision", "recall", "f1"], barmode="group", title="Classification Metrics Comparison")
        fig_m.update_layout(template=plot_template, height=370)
        st.plotly_chart(fig_m, use_container_width=True)

    with c_ch2:
        fig_vl = go.Figure()
        for r in runs:
            if r["history"] is not None:
                fig_vl.add_trace(
                    go.Scatter(x=r["history"]["epoch"], y=r["history"]["val_loss"], mode="lines", name=r["Model"])
                )
        fig_vl.update_layout(template=plot_template, height=370, title="Validation Loss Curves", xaxis_title="Epoch", yaxis_title="Val Loss")
        st.plotly_chart(fig_vl, use_container_width=True)

    if task == "classification":
        st.markdown("### Confusion Matrices")
        cm_cols = st.columns(len(runs))
        for idx, (col, r) in enumerate(zip(cm_cols, runs)):
            if r["cm"] is not None:
                with col:
                    st.caption(f"**{r['Model']}**")
                    st.plotly_chart(
                        plot_confusion_matrix(r["cm"], ds.get("class_names"), theme),
                        use_container_width=True,
                        key=f"mc_cm_{idx}",
                    )
