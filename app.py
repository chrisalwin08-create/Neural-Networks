"""NeuroLab – Neural Network Explorer (Main Application Entrypoint)."""

from __future__ import annotations

import streamlit as st

from core.tf_engine import get_tf_status
from pages import (
    activation_lab,
    algorithm_recommendation,
    dashboard,
    dataset_explorer,
    deep_vanishing_lab,
    experiments_reports,
    hyperparameter_lab,
    learning_center,
    model_comparison,
    network_builder,
    perceptron_mlp_lab,
    regularization_lab,
    training_backprop_lab,
)
from utils.theme import apply_theme
from utils.ui_components import ensure_active_dataset


st.set_page_config(
    page_title="NeuroLab | Neural Network Explorer",
    page_icon="🧠",
    layout="wide",
    initial_sidebar_state="expanded",
)

PAGE_REGISTRY = {
    "Dashboard": dashboard.render,
    "Dataset Explorer": dataset_explorer.render,
    "Algorithm Recommendation": algorithm_recommendation.render,
    "Neural Network Builder": network_builder.render,
    "Perceptron & MLP Lab": perceptron_mlp_lab.render,
    "Activation Function Lab": activation_lab.render,
    "Training, GD, SGD & Backprop Lab": training_backprop_lab.render,
    "Shallow vs Deep & Vanishing Gradient Lab": deep_vanishing_lab.render,
    "Hyperparameter Tuning Lab": hyperparameter_lab.render,
    "BatchNorm, Regularization & Dropout Lab": regularization_lab.render,
    "Model Comparison": model_comparison.render,
    "Experiments & PDF Reports": experiments_reports.render,
    "UNIT V Learning Center": learning_center.render,
}

NAV_GROUPS = {
    "OVERVIEW": ["Dashboard"],
    "DATA & SELECTION": ["Dataset Explorer", "Algorithm Recommendation"],
    "NETWORK BUILDER": ["Neural Network Builder"],
    "UNIT V INTERACTIVE LABS": [
        "Perceptron & MLP Lab",
        "Activation Function Lab",
        "Training, GD, SGD & Backprop Lab",
        "Shallow vs Deep & Vanishing Gradient Lab",
        "Hyperparameter Tuning Lab",
        "BatchNorm, Regularization & Dropout Lab",
    ],
    "ANALYSIS & CURRICULUM": [
        "Model Comparison",
        "Experiments & PDF Reports",
        "UNIT V Learning Center",
    ],
}


def main() -> None:
    if "theme" not in st.session_state:
        st.session_state["theme"] = "dark"
    if "nav_page" not in st.session_state or st.session_state["nav_page"] not in PAGE_REGISTRY:
        st.session_state["nav_page"] = "Dashboard"

    with st.sidebar:
        st.title("🧠 NeuroLab")
        st.caption("Neural Network Virtual Laboratory")

        theme_choice = st.toggle(
            "Light Theme",
            value=(st.session_state["theme"] == "light"),
            key="theme_toggle",
        )
        st.session_state["theme"] = "light" if theme_choice else "dark"

    apply_theme(st.session_state["theme"])
    ds = ensure_active_dataset()
    tf_info = get_tf_status()

    with st.sidebar:
        st.divider()
        all_pages = list(PAGE_REGISTRY.keys())
        current_idx = all_pages.index(st.session_state["nav_page"])

        for group_name, pages in NAV_GROUPS.items():
            st.caption(group_name)
            for p_name in pages:
                is_active = st.session_state["nav_page"] == p_name
                if st.button(
                    f"▶ {p_name}" if is_active else p_name,
                    key=f"nav_btn_{p_name}",
                    use_container_width=True,
                    type="primary" if is_active else "secondary",
                ):
                    st.session_state["nav_page"] = p_name
                    st.rerun()

        st.divider()
        st.caption("ACTIVE SESSION")
        st.info(f"📊 **Dataset:** {ds['dataset_name']}\n\n🎯 **Task:** {ds['task_type'].title()} ({ds['num_features']} features)")
        if tf_info["available"]:
            st.success(f"Engines: NumPy + TF {tf_info['version']}")
        else:
            st.warning("Engine: NumPy (TF Fallback)")

    selected = st.session_state.get("nav_page", all_pages[current_idx])
    try:
        PAGE_REGISTRY[selected]()
    except Exception as exc:
        st.error(f"An unexpected error occurred in '{selected}': {exc}")
        st.exception(exc)

    st.divider()
    st.caption(
        "NeuroLab v1.0.0 | Complete UNIT V Neural Networks Virtual Laboratory | Educational & Research Demonstration Only"
    )


if __name__ == "__main__":
    main()
