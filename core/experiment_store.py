"""SQLite Experiment Management Store for NeuroLab."""

from __future__ import annotations

import json
import sqlite3
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional

DEFAULT_DB_PATH = Path(__file__).resolve().parent.parent / "data" / "neurolab_experiments.db"


class ExperimentStore:
    """Lightweight SQLite persistence for experiment configurations, metrics, and histories."""

    def __init__(self, db_path: Optional[Path] = None) -> None:
        self.db_path = Path(db_path) if db_path else DEFAULT_DB_PATH
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._init_db()

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(str(self.db_path))
        conn.row_factory = sqlite3.Row
        return conn

    def _init_db(self) -> None:
        with self._connect() as conn:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS experiments (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    name TEXT NOT NULL,
                    created_at TEXT NOT NULL,
                    module TEXT NOT NULL,
                    engine TEXT NOT NULL,
                    dataset_name TEXT NOT NULL,
                    task_type TEXT NOT NULL,
                    architecture TEXT NOT NULL,
                    activation TEXT NOT NULL,
                    optimizer TEXT NOT NULL,
                    hyperparameters_json TEXT NOT NULL,
                    metrics_json TEXT NOT NULL,
                    history_json TEXT NOT NULL,
                    confusion_matrix_json TEXT,
                    notes TEXT DEFAULT ''
                )
                """
            )
            conn.commit()

    def save_experiment(self, payload: Dict[str, Any]) -> int:
        """Persist an experiment record and return its database ID."""
        created_at = payload.get("created_at") or datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        with self._connect() as conn:
            cur = conn.execute(
                """
                INSERT INTO experiments (
                    name, created_at, module, engine, dataset_name, task_type,
                    architecture, activation, optimizer, hyperparameters_json,
                    metrics_json, history_json, confusion_matrix_json, notes
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    str(payload.get("name", "Untitled Experiment")),
                    created_at,
                    str(payload.get("module", "Neural Network Builder")),
                    str(payload.get("engine", "NumPy")),
                    str(payload.get("dataset_name", "Unknown")),
                    str(payload.get("task_type", "classification")),
                    str(payload.get("architecture", "MLP")),
                    str(payload.get("activation", "relu")),
                    str(payload.get("optimizer", "adam")),
                    json.dumps(payload.get("hyperparameters", {})),
                    json.dumps(payload.get("metrics", {})),
                    json.dumps(payload.get("history", {})),
                    json.dumps(payload.get("confusion_matrix"))
                    if payload.get("confusion_matrix") is not None
                    else None,
                    str(payload.get("notes", "")),
                ),
            )
            conn.commit()
            return int(cur.lastrowid)

    def _row_to_dict(self, row: sqlite3.Row) -> Dict[str, Any]:
        return {
            "id": row["id"],
            "name": row["name"],
            "created_at": row["created_at"],
            "module": row["module"],
            "engine": row["engine"],
            "dataset_name": row["dataset_name"],
            "task_type": row["task_type"],
            "architecture": row["architecture"],
            "activation": row["activation"],
            "optimizer": row["optimizer"],
            "hyperparameters": json.loads(row["hyperparameters_json"]),
            "metrics": json.loads(row["metrics_json"]),
            "history": json.loads(row["history_json"]),
            "confusion_matrix": json.loads(row["confusion_matrix_json"])
            if row["confusion_matrix_json"]
            else None,
            "notes": row["notes"] or "",
        }

    def list_experiments(self) -> List[Dict[str, Any]]:
        """Return all saved experiments ordered newest-first."""
        with self._connect() as conn:
            rows = conn.execute("SELECT * FROM experiments ORDER BY id DESC").fetchall()
            return [self._row_to_dict(r) for r in rows]

    def get_experiment(self, exp_id: int) -> Optional[Dict[str, Any]]:
        """Retrieve a single experiment by ID."""
        with self._connect() as conn:
            row = conn.execute("SELECT * FROM experiments WHERE id = ?", (int(exp_id),)).fetchone()
            return self._row_to_dict(row) if row else None

    def delete_experiment(self, exp_id: int) -> bool:
        """Delete an experiment by ID."""
        with self._connect() as conn:
            cur = conn.execute("DELETE FROM experiments WHERE id = ?", (int(exp_id),))
            conn.commit()
            return cur.rowcount > 0
