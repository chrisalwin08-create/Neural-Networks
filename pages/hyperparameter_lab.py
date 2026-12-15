"""Hyperparameter Tuning Lab (UNIT V Topic 12)."""

from __future__ import annotations

import itertools
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from core.losses import compute_metrics
from core.numpy_nn import NumpyMLP
from utils.ui_components import ensure_active_dataset, get_theme, render_page_header


def render() -> None:
    theme = get_theme()
    plot_template = "plotly_white" if theme == "light" else "plotly_dark"
    ds = ensure_active_dataset()

    render_page_header(
        "Hyperparameter Optimization Lab",
        f"Run systematic multi-trial sweeps over learning rate, optimizer, architecture, and batch size on {ds['dataset_name']}.",
        ["Topic 12: Hyperparameter Tuning", "Grid & Random Sweeps"],
    )

    with st.container(border=True):
        c1, c2, c3 = st.columns(3)
        lrs = c1.multiselect("Learning Rates", [0.001, 0.005, 0.01, 0.03, 0.05], default=[0.005, 0.01, 0.03], key="hp_lrs")
        optimizers = c2.multiselect("Optimizers", ["adam", "minibatch_sgd", "momentum"], default=["adam", "minibatch_sgd"], key="hp_opts")
        arch_presets = c3.multiselect(
            "Hidden Architectures",
            ["[16]", "[32, 16]", "[64, 32, 16]"],
            default=["[16]", "[32, 16]"],
            key="hp_archs",
        )
        c4, c5, c6 = st.columns(3)
        batch_sizes = c4.multiselect("Batch Sizes", [16, 32, 64], default=[16, 32], key="hp_bs")
        epochs = c5.slider("Epochs per Trial", 20, 120, 45, 5, key="hp_ep")
        max_trials = c6.slider("Max Trials to Run", 2, 18, 8, key="hp_max")

    if st.button("Execute Hyperparameter Sweep", type="primary", use_container_width=True, key="hp_run"):
        if not lrs or not optimizers or not arch_presets or not batch_sizes:
            st.error("Select at least one option in every hyperparameter list.")
            return

        combos = list(itertools.product(lrs, optimizers, arch_presets, batch_sizes))[:max_trials]
        X_tr, X_te = ds["X_train"], ds["X_test"]
        y_tr, y_te = ds["y_train"], ds["y_test"]
        task = ds["task_type"]
        out_d = 1 if (task == "regression" or ds["num_classes"] <= 2) else ds["num_classes"]
        out_a = "linear" if task == "regression" else ("sigmoid" if out_d == 1 else "softmax")
        loss_n = "mse" if task == "regression" else ("bce" if out_d == 1 else "cce")

        trial_rows = []
        histories = []
        prog = st.progress(0)
        for idx, (lr, opt, arch_str, bs) in enumerate(combos):
            hidden_list = eval(arch_str)  # safe since from fixed multiselect literals
            net = NumpyMLP(
                layer_dims=[ds["num_features"]] + hidden_list + [out_d],
                hidden_activation="relu",
                output_activation=out_a,
                loss=loss_n,
                optimizer=opt,
                learning_rate=lr,
                random_state=42,
            )
            hist = net.fit(X_tr, y_tr, X_te, y_te, epochs=epochs, batch_size=bs)
            preds = net.predict(X_te)
            m, _ = compute_metrics(y_te, preds, task_type=task)
            score_val = m["r2"] if task == "regression" else m["accuracy"]
            trial_rows.append(
                {
                    "Trial": f"T{idx+1}",
                    "Learning Rate": lr,
                    "Optimizer": opt,
                    "Hidden Layers": arch_str,
                    "Batch Size": bs,
                    "Val Loss": round(hist["val_loss"][-1], 5),
                    "R²" if task == "regression" else "Accuracy": round(score_val, 4),
                    "Time (s)": round(hist["elapsed_sec"][-1], 3),
                    "_hidden": hidden_list,
                }
            )
            histories.append((f"T{idx+1} ({opt}, lr={lr}, {arch_str})", hist["val_loss"]))
            prog.progress((idx + 1) / len(combos))

        st.session_state["hp_results"] = {"rows": trial_rows, "histories": histories, "task": task, "epochs": epochs}

    hp_res = st.session_state.get("hp_results")
    if hp_res:
        task = hp_res["task"]
        score_col = "R²" if task == "regression" else "Accuracy"
        df_res = pd.DataFrame(hp_res["rows"]).sort_values(by=score_col, ascending=False)
        best = df_res.iloc[0]

        st.success(
            f"Best Trial: **{best['Trial']}** | {score_col}: **{best[score_col]:.4f}** | "
            f"Optimizer: `{best['Optimizer']}` | LR: `{best['Learning Rate']}` | Layers: `{best['Hidden Layers']}` | Batch: `{best['Batch Size']}`"
        )
        st.dataframe(df_res.drop(columns=["_hidden"]), use_container_width=True)

        g1, g2 = st.columns(2)
        with g1:
            fig_bar = px.bar(
                df_res,
                x="Trial",
                y=score_col,
                color="Optimizer",
                title=f"Validation {score_col} by Trial",
                text_auto=".3f",
            )
            fig_bar.update_layout(template=plot_template, height=360)
            st.plotly_chart(fig_bar, use_container_width=True)

        with g2:
            fig_vl = go.Figure()
            for name, vl in hp_res["histories"]:
                fig_vl.add_trace(go.Scatter(x=list(range(1, len(vl) + 1)), y=vl, mode="lines", name=name))
            fig_vl.update_layout(template=plot_template, height=360, title="Validation Loss Curves Across Trials", xaxis_title="Epoch", yaxis_title="Val Loss")
            st.plotly_chart(fig_vl, use_container_width=True)

        if st.button("Apply Winning Hyperparameters to Network Builder", type="primary", key="hp_apply_best"):
            st.session_state["builder_preset"] = {
                "hidden_layers": list(best["_hidden"]),
                "optimizer": str(best["Optimizer"]),
                "learning_rate": float(best["Learning Rate"]),
                "epochs": int(hp_res["epochs"]),
                "batch_size": int(best["Batch Size"]),
            }
            st.session_state["nav_page"] = "Neural Network Builder"
            st.rerun()
