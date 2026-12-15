"""UNIT V Neural Networks Learning Center & Interactive MCQ Quiz."""

from __future__ import annotations

import streamlit as st

from modules.learning_center_data import UNIT_V_TOPICS
from utils.ui_components import render_page_header


def render() -> None:
    render_page_header(
        "UNIT V – Neural Networks Learning Center",
        "Complete syllabus reference: theory, intuitive explanations, math formulas, exam points, live labs, and graded MCQ quizzes.",
        ["15/15 Syllabus Topics", "LaTeX Formulas", "45+ MCQ Questions"],
    )

    topic_labels = [f"{t['number']}. {t['title']}" for t in UNIT_V_TOPICS]
    c_sel, c_jump = st.columns([3, 1])
    chosen_label = c_sel.selectbox("Select UNIT V Topic", topic_labels, key="lc_topic_sel")
    idx = topic_labels.index(chosen_label)
    topic = UNIT_V_TOPICS[idx]

    if c_jump.button(f"Launch {topic['lab_page'].split(' ')[0]} Lab →", type="primary", use_container_width=True, key="lc_jump_btn"):
        st.session_state["nav_page"] = topic["lab_page"]
        st.rerun()

    st.divider()

    col_left, col_right = st.columns([1.3, 1.0])
    with col_left:
        with st.container(border=True):
            st.markdown(f"### {topic['number']}. {topic['title']}")
            st.markdown(f"**Formal Definition:** {topic['definition']}")
            st.info(f"**Simple English Explanation:** {topic['simple_explanation']}")

            st.markdown("**Mathematical Formulation:**")
            st.latex(topic["formula"])

            st.markdown(f"**Working Principle:** {topic['working_principle']}")

            st.markdown("**Step-by-Step Mechanism:**")
            for step_i, step_txt in enumerate(topic["steps"], start=1):
                st.markdown(f"{step_i}. {step_txt}")

            st.markdown(f"**Practical Example:** {topic['practical_example']}")

    with col_right:
        with st.container(border=True):
            st.markdown("#### Advantages")
            for adv in topic["advantages"]:
                st.markdown(f"- ✅ {adv}")

            st.markdown("#### Limitations")
            for lim in topic["limitations"]:
                st.markdown(f"- ⚠️ {lim}")

            st.markdown("#### Important Exam Points")
            for pt in topic["exam_points"]:
                st.markdown(f"- 📌 {pt}")

        with st.container(border=True):
            st.markdown(f"#### 📝 Topic Quiz ({len(topic['quiz'])} Questions)")
            score = 0
            answers = {}
            for q_idx, q in enumerate(topic["quiz"]):
                answers[q_idx] = st.radio(
                    f"Q{q_idx+1}. {q['question']}",
                    q["options"],
                    index=None,
                    key=f"quiz_{topic['id']}_{q_idx}",
                )

            if st.button("Check Quiz Answers", type="primary", key=f"quiz_submit_{topic['id']}"):
                for q_idx, q in enumerate(topic["quiz"]):
                    chosen = answers[q_idx]
                    correct_opt = q["options"][q["answer_index"]]
                    if chosen == correct_opt:
                        score += 1
                        st.success(f"Q{q_idx+1}: Correct! — {q['explanation']}")
                    else:
                        st.error(f"Q{q_idx+1}: Incorrect (Correct: **{correct_opt}**). — {q['explanation']}")
                st.metric("Topic Quiz Score", f"{score} / {len(topic['quiz'])}")
