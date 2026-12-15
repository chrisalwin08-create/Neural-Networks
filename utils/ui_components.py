"""Reusable UI widgets and session helpers for NeuroLab pages."""

from __future__ import annotations

from typing import Any, Dict, Optional
import streamlit as st

from core.experiment_store import ExperimentStore
from modules.data_pipeline import load_sample_dataset, prepare_tabular_dataset


def get_theme() -> str:
    return st.session_state.get("theme", "dark")


def render_page_header(title: str, subtitle: str, badges: Optional[list[str]] = None) -> None:
    badge_html = ""
    if badges:
        badge_html = " ".join(f'<span class="badge-pill">{b}</span>' for b in badges)
    st.markdown(
        f"""
        <div class="hero" style="padding: 22px 28px; margin-bottom: 18px;">
            <h1 style="font-size: 32px; margin-bottom: 4px;">{title}</h1>
            <p style="font-size: 15px; margin-bottom: 8px;">{subtitle}</p>
            <div>{badge_html}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_kpi_row(items: list[tuple[str, str, str]]) -> None:
    cols = st.columns(len(items))
    for col, (label, val, sub) in zip(cols, items):
        with col:
            st.markdown(
                f"""
                <div class="metric-card">
                    <div class="metric-title">{label}</div>
                    <div class="metric-value">{val}</div>
                    <div class="metric-sub">{sub}</div>
                </div>
                """,
                unsafe_allow_html=True,
            )


def ensure_active_dataset() -> Dict[str, Any]:
    """Ensure a default dataset is loaded in session_state so every lab works out-of-the-box."""
    if "active_dataset" not in st.session_state or st.session_state["active_dataset"] is None:
        df, target_col, task = load_sample_dataset("Breast Cancer Wisconsin (Binary)")
        features = [c for c in df.columns if c != target_col]
        st.session_state["active_dataset"] = prepare_tabular_dataset(
            df=df,
            feature_cols=features,
            target_col=target_col,
            missing_strategy="mean",
            scaling="standard",
            test_size=0.2,
            task_type=task,
            dataset_name="Breast Cancer Wisconsin (Binary)",
        )
    return st.session_state["active_dataset"]


def render_save_experiment_widget(payload: Dict[str, Any], key_prefix: str = "save_exp") -> None:
    """Reusable widget to save the latest experiment result into SQLite."""
    with st.expander("Save Experiment to History & Reports", expanded=False):
        default_name = payload.get("name", "NeuroLab Experiment")
        exp_name = st.text_input("Experiment Name", value=default_name, key=f"{key_prefix}_name")
        notes = st.text_area("Experiment Notes", value=payload.get("notes", ""), key=f"{key_prefix}_notes")
        if st.button("Save Experiment", key=f"{key_prefix}_btn", type="primary"):
            store = ExperimentStore()
            to_save = dict(payload)
            to_save["name"] = exp_name.strip() or default_name
            to_save["notes"] = notes
            exp_id = store.save_experiment(to_save)
            st.success(f"Saved experiment #{exp_id} ('{to_save['name']}') to SQLite database!")
