"""Neural Network Builder & Interactive Neural Network Visualizer."""

from __future__ import annotations

import numpy as np
import plotly.graph_objects as go
import streamlit as st

from core.losses import compute_metrics
from core.numpy_nn import NumpyMLP
from core.tf_engine import build_and_train_tf_mlp, get_tf_status
from utils.pdf_report import generate_experiment_pdf_bytes
from utils.ui_components import (
    ensure_active_dataset,
    get_theme,
    render_kpi_row,
    render_page_header,
    render_save_experiment_widget,
)
from visualizations.nn_visualizer import (
    build_network_graph,
    plot_confusion_matrix,
    plot_decision_boundary_2d,
    plot_training_curves,
)


def render() -> None:
    theme = get_theme()
    ds = ensure_active_dataset()
    tf_info = get_tf_status()
    preset = st.session_state.get("builder_preset", {})

    render_page_header(
        "Neural Network Builder & Interactive Visualizer",
        f"Build, train, and inspect NumPy & TensorFlow/Keras models on active dataset: {ds['dataset_name']}",
        ["Dual Engine", "Live Weight & Gradient Graph", "PDF Export"],
    )

    X_train, X_test = ds["X_train"], ds["X_test"]
    y_train, y_test = ds["y_train"], ds["y_test"]
    task_type = ds["task_type"]
    num_features = ds["num_features"]
    num_classes = ds["num_classes"]

    default_layers = preset.get("hidden_layers", [32, 16])
    default_hidden_str = ", ".join(str(x) for x in default_layers)

    with st.container(border=True):
        st.markdown("#### Architecture & Training Configuration")
        c1, c2, c3, c4 = st.columns(4)
        engine_options = ["NumPy Engine", "TensorFlow / Keras Engine", "Compare NumPy vs TensorFlow"]
        engine_choice = c1.selectbox("Execution Engine", engine_options, key="bld_engine")
        hidden_str = c2.text_input("Hidden Layers (comma-separated)", value=default_hidden_str, key="bld_layers")
        hidden_act = c3.selectbox(
            "Hidden Activation",
            ["relu", "leaky_relu", "tanh", "sigmoid", "linear"],
            index=["relu", "leaky_relu", "tanh", "sigmoid", "linear"].index(
                preset.get("hidden_activation", "relu")
                if preset.get("hidden_activation", "relu") in ["relu", "leaky_relu", "tanh", "sigmoid", "linear"]
                else "relu"
            ),
            key="bld_hact",
        )
        optimizer = c4.selectbox(
            "Optimizer",
            ["adam", "minibatch_sgd", "sgd", "gd", "momentum"],
            index=["adam", "minibatch_sgd", "sgd", "gd", "momentum"].index(
                preset.get("optimizer", "adam")
                if preset.get("optimizer", "adam") in ["adam", "minibatch_sgd", "sgd", "gd", "momentum"]
                else "adam"
            ),
            key="bld_opt",
        )

        c5, c6, c7, c8 = st.columns(4)
        lr = c5.number_input(
            "Learning Rate", min_value=0.0001, max_value=1.0, value=float(preset.get("learning_rate", 0.008)), format="%.4f", key="bld_lr"
        )
        epochs = c6.slider("Epochs", 10, 300, int(preset.get("epochs", 80)), step=10, key="bld_epochs")
        batch_size = c7.selectbox("Batch Size", [8, 16, 32, 64, 128], index=2, key="bld_bs")
        dropout_rate = c8.slider("Dropout Rate", 0.0, 0.6, float(preset.get("dropout_rate", 0.0)), 0.05, key="bld_drop")

        c9, c10, c11, c12 = st.columns(4)
        l1_lambda = c9.number_input("L1 Regularization (λ)", 0.0, 0.2, 0.0, 0.001, format="%.4f", key="bld_l1")
        l2_lambda = c10.number_input("L2 Regularization (λ)", 0.0, 0.2, float(preset.get("l2_lambda", 0.0)), 0.001, format="%.4f", key="bld_l2")
        use_bn = c11.checkbox("Enable Batch Normalization", value=bool(preset.get("use_batchnorm", False)), key="bld_bn")
        early_stop = c12.checkbox("Early Stopping (patience=10)", value=False, key="bld_es")

    try:
        hidden_layers = [max(1, min(256, int(x.strip()))) for x in hidden_str.split(",") if x.strip()]
        if not hidden_layers:
            hidden_layers = [16]
    except ValueError:
        st.error("Hidden layers must be comma-separated integers (e.g. `32, 16`).")
        return

    if task_type == "regression":
        out_dim, out_act, loss_fn = 1, "linear", "mse"
    elif num_classes <= 2:
        out_dim, out_act, loss_fn = 1, "sigmoid", "bce"
    else:
        out_dim, out_act, loss_fn = num_classes, "softmax", "cce"

    layer_dims = [num_features] + hidden_layers + [out_dim]

    if st.button("Train Neural Network", type="primary", use_container_width=True, key="bld_train_btn"):
        results_bundle = {}

        if engine_choice in ("NumPy Engine", "Compare NumPy vs TensorFlow"):
            np_model = NumpyMLP(
                layer_dims=layer_dims,
                hidden_activation=hidden_act,
                output_activation=out_act,
                loss=loss_fn,
                optimizer=optimizer,
                learning_rate=lr,
                l1_lambda=l1_lambda,
                l2_lambda=l2_lambda,
                dropout_rate=dropout_rate,
                use_batchnorm=use_bn,
            )
            hist = np_model.fit(
                X_train,
                y_train,
                X_test,
                y_test,
                epochs=epochs,
                batch_size=batch_size,
                early_stopping_patience=10 if early_stop else None,
            )
            y_pred_np = np_model.predict(X_test)
            metrics_np, cm_np = compute_metrics(y_test, y_pred_np, task_type=task_type)
            # Capture a training-mode forward+backward cache for Dropout/Gradient visualization
            _, train_cache = np_model.forward(X_train[:1], training=True)
            y_tr_sample = np_model._prepare_targets(y_train[:1])
            train_grads = np_model.backward(y_tr_sample, train_cache)

            results_bundle["numpy"] = {
                "model": np_model,
                "history": hist,
                "metrics": metrics_np,
                "cm": cm_np,
                "y_pred": y_pred_np,
                "params": np_model.count_parameters(),
                "time": hist["elapsed_sec"][-1] if hist["elapsed_sec"] else 0.0,
                "train_cache": train_cache,
                "train_grads": train_grads,
            }

        if engine_choice in ("TensorFlow / Keras Engine", "Compare NumPy vs TensorFlow"):
            if not tf_info["available"]:
                st.warning("TensorFlow is unavailable in this environment; showing NumPy Engine results only.")
            else:
                tf_res = build_and_train_tf_mlp(
                    X_train,
                    y_train,
                    X_test,
                    y_test,
                    hidden_layers=hidden_layers,
                    hidden_activation=hidden_act,
                    output_activation=out_act,
                    task_type=task_type,
                    num_classes=num_classes,
                    optimizer=optimizer,
                    learning_rate=lr,
                    epochs=epochs,
                    batch_size=batch_size,
                    dropout_rate=dropout_rate,
                    use_batchnorm=use_bn,
                    l1_lambda=l1_lambda,
                    l2_lambda=l2_lambda,
                    early_stopping=early_stop,
                )
                metrics_tf, cm_tf = compute_metrics(y_test, tf_res["y_pred"], task_type=task_type)
                results_bundle["tf"] = {
                    "model": tf_res["model"],
                    "history": tf_res["history"],
                    "metrics": metrics_tf,
                    "cm": cm_tf,
                    "y_pred": tf_res["y_pred"],
                    "params": tf_res["params"],
                    "time": tf_res["train_time"],
                }

        st.session_state["builder_results"] = {
            "bundle": results_bundle,
            "layer_dims": layer_dims,
            "config": {
                "engine": engine_choice,
                "hidden_act": hidden_act,
                "optimizer": optimizer,
                "lr": lr,
                "epochs": epochs,
                "batch_size": batch_size,
                "dropout": dropout_rate,
                "l1": l1_lambda,
                "l2": l2_lambda,
                "batchnorm": use_bn,
            },
        }

    res_state = st.session_state.get("builder_results")
    if not res_state:
        st.info("Configure your architecture above and click **Train Neural Network**, or preview your topology below.")
        st.plotly_chart(build_network_graph(layer_dims, mode="architecture", theme=theme), use_container_width=True)
        return

    bundle = res_state["bundle"]
    cfg = res_state["config"]

    # Show metrics for primary available engine
    primary_key = "numpy" if "numpy" in bundle else "tf"
    prim = bundle[primary_key]
    m = prim["metrics"]

    if task_type == "regression":
        render_kpi_row(
            [
                ("R² SCORE", f"{m['r2']:.4f}", f"Engine: {primary_key.upper()}"),
                ("RMSE", f"{m['rmse']:.4f}", f"MAE: {m['mae']:.4f}"),
                ("TRAIN TIME", f"{prim['time']:.3f}s", f"Epochs: {len(prim['history']['epoch'])}"),
                ("PARAMETERS", f"{prim['params']:,}", f"Arch: {'-'.join(map(str, res_state['layer_dims']))}"),
            ]
        )
    else:
        render_kpi_row(
            [
                ("TEST ACCURACY", f"{m['accuracy']:.2%}", f"Engine: {primary_key.upper()}"),
                ("F1 SCORE", f"{m['f1']:.4f}", f"P: {m['precision']:.3f} | R: {m['recall']:.3f}"),
                ("TRAIN TIME", f"{prim['time']:.3f}s", f"Epochs: {len(prim['history']['epoch'])}"),
                ("PARAMETERS", f"{prim['params']:,}", f"Arch: {'-'.join(map(str, res_state['layer_dims']))}"),
            ]
        )

    # Dual engine side-by-side comparison if both ran
    if "numpy" in bundle and "tf" in bundle:
        st.markdown("### NumPy vs TensorFlow/Keras Side-by-Side Comparison")
        np_r, tf_r = bundle["numpy"], bundle["tf"]
        comp_cols = st.columns(2)
        with comp_cols[0]:
            st.markdown("##### Manual NumPy Engine")
            st.json({"metrics": np_r["metrics"], "params": np_r["params"], "time_sec": round(np_r["time"], 4)})
            st.plotly_chart(
                plot_training_curves(np_r["history"], "MAE" if task_type == "regression" else "Accuracy", theme),
                use_container_width=True,
                key="bld_cmp_np",
            )
        with comp_cols[1]:
            st.markdown("##### TensorFlow / Keras Engine")
            st.json({"metrics": tf_r["metrics"], "params": tf_r["params"], "time_sec": round(tf_r["time"], 4)})
            st.plotly_chart(
                plot_training_curves(tf_r["history"], "MAE" if task_type == "regression" else "Accuracy", theme),
                use_container_width=True,
                key="bld_cmp_tf",
            )
    else:
        g1, g2 = st.columns([1.4, 1.0])
        with g1:
            st.plotly_chart(
                plot_training_curves(prim["history"], "MAE" if task_type == "regression" else "Accuracy", theme),
                use_container_width=True,
            )
        with g2:
            if task_type == "classification" and prim["cm"] is not None:
                st.plotly_chart(plot_confusion_matrix(prim["cm"], ds.get("class_names"), theme), use_container_width=True)
            else:
                fig_reg = go.Figure()
                fig_reg.add_trace(go.Scatter(x=y_test, y=prim["y_pred"], mode="markers", name="Predictions", marker=dict(color="#38BDF8")))
                lo, hi = float(min(y_test.min(), prim["y_pred"].min())), float(max(y_test.max(), prim["y_pred"].max()))
                fig_reg.add_trace(go.Scatter(x=[lo, hi], y=[lo, hi], mode="lines", name="Ideal y=x", line=dict(color="#F43F5E", dash="dash")))
                fig_reg.update_layout(
                    template="plotly_white" if theme == "light" else "plotly_dark",
                    height=360,
                    title="Actual vs Predicted Target",
                    xaxis_title="Actual",
                    yaxis_title="Predicted",
                )
                st.plotly_chart(fig_reg, use_container_width=True)

    # 2D Decision boundary if dataset has exactly 2 features
    if num_features == 2 and task_type == "classification" and "numpy" in bundle:
        st.plotly_chart(
            plot_decision_boundary_2d(
                bundle["numpy"]["model"].predict,
                np.vstack([X_train, X_test]),
                np.concatenate([y_train, y_test]),
                title=f"Learned 2D Decision Boundary — {ds['dataset_name']}",
                theme=theme,
            ),
            use_container_width=True,
        )

    # Interactive Neural Network Visualizer
    st.divider()
    st.markdown("### Interactive Neural Network Visualizer")
    if "numpy" in bundle:
        np_m: NumpyMLP = bundle["numpy"]["model"]
        viz_mode = st.radio(
            "Visualization Mode",
            ["architecture", "forward", "backward", "dropout"],
            format_func=lambda x: {
                "architecture": "Architecture & Learned Weights",
                "forward": "Forward Propagation Activations",
                "backward": "Backward Gradient Flow (|dW|)",
                "dropout": "Dropout Mask Behaviour (Training Step)",
            }[x],
            horizontal=True,
            key="bld_viz_mode",
        )
        t_cache = bundle["numpy"]["train_cache"]
        t_grads = bundle["numpy"]["train_grads"]
        fig_nn = build_network_graph(
            layer_dims=np_m.layer_dims,
            weights=np_m.weights,
            biases=np_m.biases,
            activations=t_cache["activations"],
            grad_dW=t_grads["dW"],
            dropout_masks=t_cache["dropout_masks"],
            mode=viz_mode,
            theme=theme,
        )
        st.plotly_chart(fig_nn, use_container_width=True)
    else:
        st.info("Switch engine to NumPy or Compare mode to inspect individual neuron activations, backward gradients, and dropout masks.")

    # Save & Instant PDF Export
    exp_payload = {
        "name": f"{ds['dataset_name'][:20]} ({cfg['hidden_act'].upper()} {'-'.join(map(str, res_state['layer_dims']))})",
        "module": "Neural Network Builder",
        "engine": cfg["engine"],
        "dataset_name": ds["dataset_name"],
        "task_type": task_type,
        "architecture": "-".join(map(str, res_state["layer_dims"])),
        "activation": cfg["hidden_act"],
        "optimizer": cfg["optimizer"],
        "hyperparameters": cfg,
        "metrics": prim["metrics"],
        "history": prim["history"],
        "confusion_matrix": prim["cm"].tolist() if prim["cm"] is not None else None,
    }
    col_s, col_p = st.columns([2, 1])
    with col_s:
        render_save_experiment_widget(exp_payload, key_prefix="bld_save")
    with col_p:
        pdf_bytes = generate_experiment_pdf_bytes(exp_payload)
        st.download_button(
            "Download PDF Report",
            data=pdf_bytes,
            file_name="neurolab_experiment_report.pdf",
            mime="application/pdf",
            use_container_width=True,
        )
