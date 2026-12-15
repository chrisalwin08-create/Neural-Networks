"""Smart Algorithm Recommendation page."""

from __future__ import annotations

import plotly.graph_objects as go
import streamlit as st

from core.tf_engine import get_tf_status
from modules.recommender import recommend_algorithms
from utils.ui_components import ensure_active_dataset, get_theme, render_kpi_row, render_page_header


def render() -> None:
    theme = get_theme()
    ds = ensure_active_dataset()
    tf_info = get_tf_status()

    render_page_header(
        "Smart Algorithm Recommendation Engine",
        "Analyze dataset modality, dimensionality, separability, and compute resources to select the optimal neural network.",
        ["Automatic Analysis", "Linear Probe Check", "One-Click Apply"],
    )

    mode = st.radio("Selection Mode", ["Analyze Active Dataset (Automatic)", "Custom Scenario Planner (Manual Input)"], horizontal=True)

    if mode.startswith("Analyze"):
        modality = ds.get("modality", "numerical")
        task_type = ds["task_type"]
        n_samples = ds["n_samples"]
        n_features = ds["num_features"]
        n_classes = ds["num_classes"]
        X_probe = ds["X_train"]
        y_probe = ds["y_train"]
        label_name = ds["dataset_name"]
    else:
        c1, c2, c3 = st.columns(3)
        modality = c1.selectbox("Data Modality", ["numerical", "medical_image", "live_sensor"])
        task_type = c2.selectbox("Task Type", ["classification", "regression"])
        n_samples = c3.number_input("Number of Samples", min_value=20, max_value=1000000, value=500, step=50)
        c4, c5 = st.columns(2)
        n_features = c4.number_input("Input Features / Dimensions", min_value=1, max_value=10000, value=16)
        n_classes = c5.number_input("Number of Classes (if classification)", min_value=2, max_value=100, value=2)
        X_probe, y_probe = None, None
        label_name = "Custom Planned Scenario"

    rec = recommend_algorithms(
        modality=modality,
        task_type=task_type,
        n_samples=int(n_samples),
        n_features=int(n_features),
        n_classes=int(n_classes),
        tf_available=tf_info["available"],
        has_gpu=tf_info["gpus"] > 0,
        X_sample=X_probe,
        y_sample=y_probe,
    )
    ana = rec["analysis"]

    lin_str = f"{ana['linear_probe_accuracy']:.1%}" if ana["linear_probe_accuracy"] is not None else "N/A"
    render_kpi_row(
        [
            ("TARGET DATASET", label_name[:22], f"Modality: {ana['modality']}"),
            ("SHAPE & TASK", f"{ana['n_samples']} x {ana['n_features']}", f"{ana['task_type'].title()} ({ana['n_classes']} cls)"),
            ("LINEAR SEPARABILITY", lin_str, "Logistic Probe Baseline"),
            ("COMPUTE PROFILE", ana["compute_profile"], f"GPU Count: {tf_info['gpus']}"),
        ]
    )

    st.write("")
    primary = rec["primary"]
    st.markdown("### Primary Recommended Algorithm")
    with st.container(border=True):
        p1, p2 = st.columns([3, 1])
        p1.markdown(f"#### 🏆 {primary['algorithm']}  `Score: {primary['score']}/100`")
        p1.write(f"**Preferred Engine:** {primary['engine']}")
        p1.write(f"**Why Recommended:** {primary['reason']}")
        p1.json(primary["suggested_config"])
        if modality != "medical_image":
            if p2.button("Apply to Network Builder", type="primary", use_container_width=True, key="rec_apply_primary"):
                st.session_state["builder_preset"] = primary["suggested_config"]
                st.session_state["nav_page"] = "Neural Network Builder"
                st.rerun()

    st.markdown("### Alternative Choices & Suitability Scores")
    ranked = rec["all_ranked"]
    fig = go.Figure(
        go.Bar(
            x=[r["score"] for r in ranked],
            y=[r["algorithm"] for r in ranked],
            orientation="h",
            marker_color=["#10B981" if i == 0 else "#3B82F6" for i in range(len(ranked))],
            text=[f"{r['score']}/100" for r in ranked],
            textposition="outside",
        )
    )
    fig.update_layout(
        template="plotly_white" if theme == "light" else "plotly_dark",
        height=260,
        xaxis=dict(range=[0, 110], title="Suitability Score"),
        yaxis=dict(autorange="reversed"),
        margin=dict(l=20, r=20, t=20, b=30),
    )
    st.plotly_chart(fig, use_container_width=True)

    for idx, alt in enumerate(rec["alternatives"]):
        with st.container(border=True):
            a1, a2 = st.columns([3, 1])
            a1.markdown(f"**Alternative {idx+1}: {alt['algorithm']}** (`{alt['score']}/100` | {alt['engine']})")
            a1.write(alt["reason"])
            if modality != "medical_image":
                if a2.button("Use Alternative", key=f"rec_alt_{idx}", use_container_width=True):
                    st.session_state["builder_preset"] = alt["suggested_config"]
                    st.session_state["nav_page"] = "Neural Network Builder"
                    st.rerun()
