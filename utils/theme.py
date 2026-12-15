"""Hybrid Dark Navy & Light Theme system for NeuroLab."""

from __future__ import annotations

import streamlit as st


def apply_theme(theme: str = "dark") -> None:
    """Inject responsive Hybrid AI-Lab CSS matching Dark Navy or Light mode."""
    if theme == "light":
        bg = "#F1F5F9"
        sidebar_bg = "#FFFFFF"
        card_bg = "#FFFFFF"
        border = "#CBD5E1"
        text = "#0F172A"
        muted = "#475569"
        hero_grad = "linear-gradient(125deg, #1E3A8A, #4F46E5)"
        hero_text = "#FFFFFF"
        hero_sub = "#E0E7FF"
    else:
        bg = "#0B1020"
        sidebar_bg = "#111A2E"
        card_bg = "#151F35"
        border = "#293957"
        text = "#F1F5F9"
        muted = "#A5B4CC"
        hero_grad = "linear-gradient(125deg, #17294B 0%, #1F2452 55%, #2B1E54 100%)"
        hero_text = "#FFFFFF"
        hero_sub = "#C4D0E8"

    st.markdown(
        f"""
        <style>
        .stApp {{
            background-color: {bg};
            color: {text};
        }}
        [data-testid="stSidebar"] {{
            background-color: {sidebar_bg};
            border-right: 1px solid {border};
        }}
        .hero {{
            padding: 30px 34px;
            border-radius: 18px;
            background: {hero_grad};
            border: 1px solid rgba(99, 102, 241, 0.35);
            box-shadow: 0 12px 30px rgba(0, 0, 0, 0.25);
            margin-bottom: 22px;
        }}
        .hero h1 {{
            font-size: 40px;
            font-weight: 800;
            color: {hero_text};
            margin-bottom: 6px;
            letter-spacing: -0.5px;
        }}
        .hero p {{
            font-size: 16px;
            color: {hero_sub};
            margin: 4px 0;
        }}
        .metric-card {{
            background: {card_bg};
            padding: 18px 20px;
            border-radius: 14px;
            border: 1px solid {border};
            box-shadow: 0 4px 14px rgba(0, 0, 0, 0.12);
            height: 100%;
        }}
        .metric-title {{
            color: {muted};
            font-size: 12px;
            font-weight: 600;
            letter-spacing: 0.06em;
            text-transform: uppercase;
        }}
        .metric-value {{
            font-size: 28px;
            font-weight: 800;
            color: {text};
            margin: 4px 0;
        }}
        .metric-sub {{
            color: #38BDF8;
            font-size: 12px;
            font-weight: 500;
        }}
        .lab-card {{
            background: {card_bg};
            padding: 18px 20px;
            border-radius: 14px;
            border: 1px solid {border};
            margin-bottom: 14px;
        }}
        .badge-pill {{
            display: inline-block;
            padding: 3px 10px;
            border-radius: 999px;
            font-size: 12px;
            font-weight: 600;
            background: rgba(59, 130, 246, 0.18);
            color: #38BDF8;
            border: 1px solid rgba(56, 189, 248, 0.35);
            margin-right: 6px;
        }}
        </style>
        """,
        unsafe_allow_html=True,
    )
