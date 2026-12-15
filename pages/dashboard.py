"""Dashboard page for NeuroLab – Neural Network Explorer."""

from __future__ import annotations

import plotly.graph_objects as go
import streamlit as st

from core.experiment_store import ExperimentStore
from core.tf_engine import get_tf_status
from modules.learning_center_data import UNIT_V_TOPICS
from utils.ui_components import ensure_active_dataset, get_theme, render_kpi_row


def render() -> None:
    theme = get_theme()
    ds = ensure_active_dataset()
    tf_info = get_tf_status()
    store = ExperimentStore()
    saved_count = len(store.list_experiments())

    st.markdown(
        """
        <div class="hero">
            <h1>NeuroLab 🧠</h1>
            <p>Interactive Neural Network Virtual Laboratory & UNIT V Experimentation Platform</p>
            <p style="font-size: 14px; opacity: 0.9;">
                Understand the Mathematics · Build Dual-Engine Networks · Visualize Gradients · Generate Academic Reports
            </p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    engine_label = f"NumPy + TF {tf_info['version']}" if tf_info["available"] else "NumPy (TF Fallback)"
    render_kpi_row(
        [
            ("INPUT MODALITIES", "03", "Numerical · Medical Image · Live Sensor"),
            ("UNIT V COVERAGE", f"{len(UNIT_V_TOPICS)}/15", "Interactive Labs + Quizzes"),
            ("ML ENGINES", "02", engine_label),
            ("SAVED EXPERIMENTS", f"{saved_count:02d}", f"Active: {ds['dataset_name'][:22]}"),
        ]
    )

    st.write("")
    st.subheader("Quick Launch Workspaces")
    c1, c2, c3 = st.columns(3)

    with c1:
        with st.container(border=True):
            st.markdown("#### 📊 Data & Input Systems")
            st.write("Load CSV/Excel datasets, medical PNG/JPG/DICOM images, or stream live ESP32/Arduino & simulated sensors.")
            if st.button("Open Dataset Explorer", use_container_width=True, key="dash_btn_data"):
                st.session_state["nav_page"] = "Dataset Explorer"
                st.rerun()

    with c2:
        with st.container(border=True):
            st.markdown("#### 🏗️ Dual-Engine Builder")
            st.write("Design MLPs & DNNs with NumPy or TensorFlow/Keras, inspect weights, forward pass & gradient flow.")
            if st.button("Open Network Builder", use_container_width=True, key="dash_btn_builder"):
                st.session_state["nav_page"] = "Neural Network Builder"
                st.rerun()

    with c3:
        with st.container(border=True):
            st.markdown("#### 🎓 UNIT V Learning Center")
            st.write("Study definitions, math formulas, step-by-step derivations, exam notes & 45 interactive MCQs.")
            if st.button("Open Learning Center", use_container_width=True, key="dash_btn_learn"):
                st.session_state["nav_page"] = "UNIT V Learning Center"
                st.rerun()

    st.divider()
    st.subheader("Complete UNIT V – Neural Networks Syllabus")

    for i in range(0, len(UNIT_V_TOPICS), 3):
        cols = st.columns(3)
        for j, col in enumerate(cols):
            if i + j < len(UNIT_V_TOPICS):
                topic = UNIT_V_TOPICS[i + j]
                with col:
                    with st.container(border=True):
                        st.markdown(f"**{topic['number']}. {topic['title']}**")
                        st.caption(topic["definition"][:95] + "...")
                        if st.button(
                            f"Open {topic['lab_page'].split(' ')[0]} Lab",
                            key=f"dash_topic_{topic['id']}",
                            use_container_width=True,
                        ):
                            st.session_state["nav_page"] = topic["lab_page"]
                            st.rerun()

    st.divider()
    st.subheader("NeuroLab End-to-End Architecture")

    stages = [
        "1. Multi-Modal Input (CSV / Medical Image / Live Sensor)",
        "2. Preprocessing & Feature Scaling",
        "3. Smart Algorithm Recommendation",
        "4. Dual Engine Training (NumPy / TensorFlow)",
        "5. Gradient & Network Visualization",
        "6. Comparison, SQLite History & PDF Report",
    ]
    fig = go.Figure(
        go.Funnel(
            y=stages,
            x=[100, 90, 80, 70, 60, 50],
            textinfo="label",
            marker={"color": ["#38BDF8", "#3B82F6", "#6366F1", "#8B5CF6", "#A855F7", "#10B981"]},
        )
    )
    fig.update_layout(
        template="plotly_white" if theme == "light" else "plotly_dark",
        height=340,
        paper_bgcolor="#F1F5F9" if theme == "light" else "#0B1020",
        plot_bgcolor="#F1F5F9" if theme == "light" else "#0B1020",
        margin=dict(l=20, r=20, t=20, b=20),
    )
    st.plotly_chart(fig, use_container_width=True)
