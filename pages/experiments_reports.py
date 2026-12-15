"""Experiment Management & PDF Report Generation Page."""

from __future__ import annotations

import json
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from core.experiment_store import ExperimentStore
from utils.pdf_report import generate_experiment_pdf_bytes
from utils.ui_components import get_theme, render_page_header
from visualizations.nn_visualizer import plot_confusion_matrix, plot_training_curves


def render() -> None:
    theme = get_theme()
    plot_template = "plotly_white" if theme == "light" else "plotly_dark"
    store = ExperimentStore()

    render_page_header(
        "Experiment Management & Academic PDF Reports",
        "Inspect saved experiments from SQLite, compare runs side-by-side, export JSON/CSV, or download formatted PDF reports.",
        ["SQLite Persistence", "Side-by-Side Comparison", "PDF Report Generator"],
    )

    experiments = store.list_experiments()
    if not experiments:
        st.info(
            "No saved experiments yet. Train a model in **Neural Network Builder** or **Medical Image Data** and click "
            "**Save Experiment**, or create a quick baseline record below."
        )
        if st.button("Create Sample Baseline Record from Active Run", key="exp_seed_btn"):
            store.save_experiment(
                {
                    "name": "Baseline Breast Cancer MLP",
                    "module": "Neural Network Builder",
                    "engine": "NumPy Engine",
                    "dataset_name": "Breast Cancer Wisconsin (Binary)",
                    "task_type": "classification",
                    "architecture": "30-32-16-1",
                    "activation": "relu",
                    "optimizer": "adam",
                    "hyperparameters": {"lr": 0.008, "epochs": 60, "batch_size": 32},
                    "metrics": {"accuracy": 0.9649, "precision": 0.9722, "recall": 0.9722, "f1": 0.9722},
                    "history": {"epoch": [1, 20, 40, 60], "train_loss": [0.62, 0.21, 0.09, 0.05], "val_loss": [0.59, 0.22, 0.11, 0.08]},
                    "notes": "Sample saved experiment configuration.",
                }
            )
            st.rerun()
        return

    # Summary Table
    summary_rows = []
    for e in experiments:
        m = e["metrics"]
        main_score = m.get("accuracy", m.get("r2", 0.0))
        summary_rows.append(
            {
                "ID": e["id"],
                "Name": e["name"],
                "Date": e["created_at"],
                "Engine": e["engine"],
                "Dataset": e["dataset_name"],
                "Architecture": e["architecture"],
                "Activation": e["activation"],
                "Optimizer": e["optimizer"],
                "Primary Score": round(float(main_score), 4),
            }
        )
    df_sum = pd.DataFrame(summary_rows)
    st.markdown(f"### Saved Experiment History ({len(df_sum)} records)")
    st.dataframe(df_sum, use_container_width=True)

    # Export all
    ex1, ex2 = st.columns(2)
    ex1.download_button(
        "Export All Experiments (CSV)",
        data=df_sum.to_csv(index=False).encode("utf-8"),
        file_name="neurolab_experiments.csv",
        mime="text/csv",
        use_container_width=True,
    )
    ex2.download_button(
        "Export Full History (JSON)",
        data=json.dumps(experiments, indent=2).encode("utf-8"),
        file_name="neurolab_experiments.json",
        mime="application/json",
        use_container_width=True,
    )

    st.divider()
    tab_inspect, tab_cmp = st.tabs(["📄 Inspect & Generate PDF Report", "⚖️ Compare Saved Experiments"])

    with tab_inspect:
        exp_map = {f"#{e['id']} — {e['name']} ({e['created_at']})": e for e in experiments}
        sel_label = st.selectbox("Select Experiment", list(exp_map.keys()), key="exp_sel")
        exp = exp_map[sel_label]

        c_info, c_act = st.columns([2, 1])
        with c_info:
            st.markdown(f"#### {exp['name']}")
            st.write(
                f"**Dataset:** {exp['dataset_name']} | **Task:** {exp['task_type']} | "
                f"**Engine:** {exp['engine']} | **Arch:** `{exp['architecture']}` | "
                f"**Act:** `{exp['activation']}` | **Opt:** `{exp['optimizer']}`"
            )
            st.json({"metrics": exp["metrics"], "hyperparameters": exp["hyperparameters"]})
            if exp["notes"]:
                st.info(f"Notes: {exp['notes']}")

        with c_act:
            pdf_bytes = generate_experiment_pdf_bytes(exp)
            st.download_button(
                "📥 Download PDF Report",
                data=pdf_bytes,
                file_name=f"NeuroLab_Report_{exp['id']}.pdf",
                mime="application/pdf",
                type="primary",
                use_container_width=True,
            )
            st.write("")
            confirm_del = st.checkbox("Confirm delete this experiment", key=f"del_chk_{exp['id']}")
            if st.button("Delete Experiment", disabled=not confirm_del, key=f"del_btn_{exp['id']}", use_container_width=True):
                store.delete_experiment(exp["id"])
                st.success(f"Deleted experiment #{exp['id']}.")
                st.rerun()

        if exp["history"].get("train_loss"):
            st.plotly_chart(
                plot_training_curves(exp["history"], "MAE" if exp["task_type"] == "regression" else "Accuracy", theme),
                use_container_width=True,
            )
        if exp["confusion_matrix"] is not None:
            st.plotly_chart(plot_confusion_matrix(pd.DataFrame(exp["confusion_matrix"]).to_numpy(), theme=theme), use_container_width=True)

    with tab_cmp:
        sel_multi = st.multiselect("Select 2 or More Experiments to Compare", list(exp_map.keys()), default=list(exp_map.keys())[:2], key="exp_cmp_sel")
        if len(sel_multi) >= 2:
            chosen = [exp_map[k] for k in sel_multi]
            cmp_rows = []
            fig_c = go.Figure()
            for e in chosen:
                cmp_rows.append(
                    {
                        "ID": e["id"],
                        "Name": e["name"],
                        "Engine": e["engine"],
                        "Arch": e["architecture"],
                        "Activation": e["activation"],
                        "Optimizer": e["optimizer"],
                        **{k: round(float(v), 4) if isinstance(v, (int, float)) else v for k, v in e["metrics"].items()},
                    }
                )
                if e["history"].get("val_loss"):
                    epochs = e["history"].get("epoch", list(range(1, len(e["history"]["val_loss"]) + 1)))
                    fig_c.add_trace(go.Scatter(x=epochs, y=e["history"]["val_loss"], mode="lines", name=f"#{e['id']} {e['name'][:20]}"))
            st.dataframe(pd.DataFrame(cmp_rows), use_container_width=True)
            fig_c.update_layout(template=plot_template, height=360, title="Validation Loss Overlay", xaxis_title="Epoch", yaxis_title="Val Loss")
            st.plotly_chart(fig_c, use_container_width=True)
        else:
            st.info("Select at least 2 saved experiments above to compare.")
