"""Integration tests for data pipelines, medical images, live sensors, recommender, SQLite, PDF & Streamlit App."""

from __future__ import annotations

from pathlib import Path
import numpy as np
import pandas as pd

from core.experiment_store import ExperimentStore
from modules.data_pipeline import load_sample_dataset, parse_uploaded_tabular, prepare_tabular_dataset
from modules.learning_center_data import UNIT_V_TOPICS
from modules.medical_image import generate_medical_phantom_dataset, preprocess_image_batch
from modules.recommender import recommend_algorithms
from modules.sensor_pipeline import generate_simulated_sensor_batch, parse_sensor_payload
from utils.pdf_report import generate_experiment_pdf_bytes
from visualizations.nn_visualizer import build_network_graph


def test_numerical_pipeline_and_csv_excel():
    df, tgt, task = load_sample_dataset("Iris Flowers (Multiclass)")
    prep = prepare_tabular_dataset(df, [c for c in df.columns if c != tgt], tgt, scaling="standard", task_type=task)
    assert prep["num_classes"] == 3
    assert prep["X_train"].shape[1] == 4

    csv_bytes = df.head(20).to_csv(index=False).encode("utf-8")
    parsed_df = parse_uploaded_tabular(csv_bytes, "iris.csv")
    assert len(parsed_df) == 20


def test_medical_phantom_pipeline():
    X, y, names = generate_medical_phantom_dataset(samples_per_class=10, image_size=32, grayscale=False)
    assert X.shape == (20, 32, 32, 3)
    assert len(names) == 2
    X_tr, X_val, y_tr, y_val = preprocess_image_batch(X, y, norm_mode="[0, 1]", val_size=0.2)
    assert X_tr.max() <= 1.0 and X_tr.min() >= 0.0
    assert len(y_tr) + len(y_val) == 20


def test_sensor_simulator_and_parser():
    batch = generate_simulated_sensor_batch(n_points=25)
    assert len(batch) == 25
    assert "temperature_c" in batch.columns

    pkt_json = parse_sensor_payload('{"temperature_c": 27.5, "humidity_pct": 55.1}', step_idx=1)
    assert pkt_json is not None and pkt_json["temperature_c"] == 27.5

    pkt_csv = parse_sensor_payload("26.1,51.2,0.12", step_idx=2)
    assert pkt_csv is not None and pkt_csv["ecg_mv"] == 0.12


def test_recommender_and_visualizer():
    rec = recommend_algorithms(modality="numerical", task_type="classification", n_samples=250, n_features=10, n_classes=3)
    assert rec["primary"]["score"] >= 80
    assert len(rec["alternatives"]) >= 1

    fig = build_network_graph([4, 6, 3], mode="architecture")
    assert len(fig.data) > 0


def test_experiment_store_and_pdf_generation(tmp_path: Path):
    db_file = tmp_path / "test_exp.db"
    store = ExperimentStore(db_path=db_file)
    exp_id = store.save_experiment(
        {
            "name": "Test PDF Run",
            "module": "Builder",
            "engine": "NumPy",
            "dataset_name": "Iris",
            "task_type": "classification",
            "architecture": "4-8-3",
            "activation": "relu",
            "optimizer": "adam",
            "hyperparameters": {"lr": 0.01, "epochs": 10},
            "metrics": {"accuracy": 0.95, "precision": 0.95, "recall": 0.95, "f1": 0.95},
            "history": {"epoch": [1, 2], "train_loss": [0.9, 0.3], "val_loss": [0.95, 0.35], "train_metric": [0.5, 0.92], "val_metric": [0.48, 0.95]},
            "confusion_matrix": [[5, 0], [1, 4]],
        }
    )
    fetched = store.get_experiment(exp_id)
    assert fetched is not None
    pdf_bytes = generate_experiment_pdf_bytes(fetched)
    assert pdf_bytes[:4] == b"%PDF"
    assert store.delete_experiment(exp_id) is True


def test_learning_center_completeness():
    assert len(UNIT_V_TOPICS) == 15
    for t in UNIT_V_TOPICS:
        assert len(t["quiz"]) >= 3
        assert t["formula"]
        assert t["definition"]
