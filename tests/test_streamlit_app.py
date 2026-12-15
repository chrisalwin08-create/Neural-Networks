"""End-to-end Streamlit AppTest smoke, navigation & interactive experiment tests."""

from __future__ import annotations

from pathlib import Path
from streamlit.testing.v1 import AppTest

APP_PATH = Path(__file__).resolve().parent.parent / "app.py"


def test_app_boots_and_navigates_all_pages():
    at = AppTest.from_file(str(APP_PATH), default_timeout=30)
    at.run()
    assert not at.exception

    pages_to_visit = [
        "Dataset Explorer",
        "Algorithm Recommendation",
        "Neural Network Builder",
        "Perceptron & MLP Lab",
        "Activation Function Lab",
        "Training, GD, SGD & Backprop Lab",
        "Shallow vs Deep & Vanishing Gradient Lab",
        "Hyperparameter Tuning Lab",
        "BatchNorm, Regularization & Dropout Lab",
        "Model Comparison",
        "Experiments & PDF Reports",
        "UNIT V Learning Center",
        "Dashboard",
    ]

    for page_name in pages_to_visit:
        at.session_state["nav_page"] = page_name
        at.run()
        assert not at.exception, f"Exception on page {page_name}: {at.exception}"


def test_interactive_builder_and_labs_run_cleanly():
    at = AppTest.from_file(str(APP_PATH), default_timeout=45)
    at.run()

    # 1. Train Neural Network in Builder
    at.session_state["nav_page"] = "Neural Network Builder"
    at.run()
    [b for b in at.button if b.key == "bld_train_btn"][0].click().run()
    assert not at.exception
    assert "builder_results" in at.session_state

    # 2. Vanishing Gradient Lab
    at.session_state["nav_page"] = "Shallow vs Deep & Vanishing Gradient Lab"
    at.run()
    [b for b in at.button if b.key == "vg_run"][0].click().run()
    assert not at.exception

    # 3. Model Comparison
    at.session_state["nav_page"] = "Model Comparison"
    at.run()
    [b for b in at.button if b.key == "mc_run"][0].click().run()
    assert not at.exception
    assert "mc_runs" in at.session_state

    # 4. Activation Function Dying ReLU Lab
    at.session_state["nav_page"] = "Activation Function Lab"
    at.run()
    [b for b in at.button if b.key == "dr_run"][0].click().run()
    assert not at.exception

    # 5. Backprop & Optimizer Lab
    at.session_state["nav_page"] = "Training, GD, SGD & Backprop Lab"
    at.run()
    [b for b in at.button if b.key == "bp_apply"][0].click().run()
    assert not at.exception
    [b for b in at.button if b.key == "opt_run"][0].click().run()
    assert not at.exception

    # 6. Hyperparameter Tuning Lab
    at.session_state["nav_page"] = "Hyperparameter Tuning Lab"
    at.run()
    [b for b in at.button if b.key == "hp_run"][0].click().run()
    assert not at.exception
    assert "hp_results" in at.session_state

    # 7. BatchNorm, Regularization & Dropout Lab
    at.session_state["nav_page"] = "BatchNorm, Regularization & Dropout Lab"
    at.run()
    [b for b in at.button if b.key == "bn_run"][0].click().run()
    assert not at.exception
    [b for b in at.button if b.key == "reg_run"][0].click().run()
    assert not at.exception
    [b for b in at.button if b.key == "drop_run"][0].click().run()
    assert not at.exception

    # 8. Dataset Explorer Sensor Simulator & Medical Phantom Generation
    at.session_state["nav_page"] = "Dataset Explorer"
    at.run()
    [b for b in at.button if b.key == "med_gen_btn"][0].click().run()
    assert not at.exception
    [b for b in at.button if b.key == "sim_batch"][0].click().run()
    assert not at.exception
    assert len(at.session_state["sensor_buffer"]) >= 30
