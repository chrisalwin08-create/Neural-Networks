"""Downloadable PDF Report Generator using fpdf2 and matplotlib."""

from __future__ import annotations

from datetime import datetime
from io import BytesIO
from typing import Any, Dict, List, Optional
import tempfile
import os
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from fpdf import FPDF, XPos, YPos


def _safe_ascii(text: Any) -> str:
    """Ensure text renders cleanly in built-in PDF Helvetica fonts."""
    return str(text).encode("latin-1", "replace").decode("latin-1")


def _render_training_plot_png(history: Dict[str, List[Any]], task_type: str) -> Optional[str]:
    train_loss = history.get("train_loss", [])
    if not train_loss:
        return None
    epochs = history.get("epoch", list(range(1, len(train_loss) + 1)))
    val_loss = history.get("val_loss", [])
    tr_m = history.get("train_metric", [])
    val_m = history.get("val_metric", [])

    fig, axes = plt.subplots(1, 2 if tr_m else 1, figsize=(9, 3.3), dpi=150)
    if not tr_m:
        axes = [axes]

    axes[0].plot(epochs, train_loss, label="Train Loss", color="#2563EB", linewidth=2)
    if val_loss:
        axes[0].plot(epochs, val_loss, label="Val Loss", color="#E11D48", linestyle="--", linewidth=2)
    axes[0].set_title("Loss Curve")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Loss")
    axes[0].grid(alpha=0.3)
    axes[0].legend()

    if tr_m:
        m_label = "MAE" if task_type == "regression" else "Accuracy"
        axes[1].plot(epochs, tr_m, label=f"Train {m_label}", color="#059669", linewidth=2)
        if val_m:
            axes[1].plot(epochs, val_m, label=f"Val {m_label}", color="#7C3AED", linestyle="--", linewidth=2)
        axes[1].set_title(f"{m_label} Curve")
        axes[1].set_xlabel("Epoch")
        axes[1].set_ylabel(m_label)
        axes[1].grid(alpha=0.3)
        axes[1].legend()

    plt.tight_layout()
    tmp = tempfile.NamedTemporaryFile(delete=False, suffix=".png")
    fig.savefig(tmp.name, bbox_inches="tight")
    plt.close(fig)
    tmp.close()
    return tmp.name


def _render_cm_png(cm_data: List[List[int]]) -> Optional[str]:
    cm = np.asarray(cm_data)
    if cm.ndim != 2 or cm.size == 0:
        return None
    fig, ax = plt.subplots(figsize=(4.2, 3.6), dpi=150)
    im = ax.imshow(cm, cmap="Blues")
    fig.colorbar(im, ax=ax)
    ax.set_title("Confusion Matrix")
    ax.set_xlabel("Predicted")
    ax.set_ylabel("True")
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            val = cm[i, j]
            color = "white" if val > cm.max() / 2 else "black"
            ax.text(j, i, str(val), ha="center", va="center", color=color, fontsize=10)
    plt.tight_layout()
    tmp = tempfile.NamedTemporaryFile(delete=False, suffix=".png")
    fig.savefig(tmp.name, bbox_inches="tight")
    plt.close(fig)
    tmp.close()
    return tmp.name


def _interpret_experiment(exp: Dict[str, Any]) -> tuple[str, str]:
    metrics = exp.get("metrics", {})
    history = exp.get("history", {})
    task_type = exp.get("task_type", "classification")

    tr_loss = history.get("train_loss", [])
    val_loss = history.get("val_loss", [])
    gap_note = ""
    if tr_loss and val_loss:
        gap = val_loss[-1] - tr_loss[-1]
        if gap > 0.15:
            gap_note = (
                "Validation loss exceeds training loss noticeably, suggesting mild-to-moderate overfitting; "
                "increasing Dropout, L2 regularization, or Early Stopping patience tuning is recommended."
            )
        else:
            gap_note = (
                "Training and validation losses remain closely aligned, indicating healthy generalization "
                "without severe overfitting."
            )

    if task_type == "regression":
        r2 = metrics.get("r2", 0.0)
        rmse = metrics.get("rmse", 0.0)
        interp = f"The regression model achieved R2 = {r2:.4f} and RMSE = {rmse:.4f}. {gap_note}"
        concl = (
            "Strong predictive fit achieved on the continuous target."
            if r2 >= 0.7
            else "Moderate fit; consider feature scaling, tuning learning rate, or adjusting depth/width."
        )
    else:
        acc = metrics.get("accuracy", 0.0)
        f1 = metrics.get("f1", 0.0)
        interp = f"The classifier achieved Accuracy = {acc:.2%} and F1 Score = {f1:.4f}. {gap_note}"
        concl = (
            "High classification reliability observed across evaluation metrics."
            if acc >= 0.85
            else "Baseline performance achieved; further hyperparameter tuning or deeper features may improve accuracy."
        )
    return interp, concl


def generate_experiment_pdf_bytes(exp: Dict[str, Any]) -> bytes:
    """Generate a complete academic PDF report for an experiment and return bytes."""
    pdf = FPDF()
    pdf.set_auto_page_break(auto=True, margin=15)
    pdf.add_page()

    # Header Banner
    pdf.set_fill_color(17, 26, 46)
    pdf.rect(0, 0, 210, 32, "F")
    pdf.set_text_color(255, 255, 255)
    pdf.set_font("Helvetica", "B", 18)
    pdf.cell(0, 12, _safe_ascii("NeuroLab - Neural Network Experiment Report"), new_x=XPos.LMARGIN, new_y=YPos.NEXT)
    pdf.set_font("Helvetica", "", 10)
    pdf.cell(0, 6, _safe_ascii(f"Generated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')} | UNIT V Academic Lab"), new_x=XPos.LMARGIN, new_y=YPos.NEXT)
    pdf.ln(10)

    # Overview Section
    pdf.set_text_color(15, 23, 42)
    pdf.set_font("Helvetica", "B", 13)
    pdf.cell(0, 8, _safe_ascii(f"1. Experiment Overview: {exp.get('name', 'Untitled')}"), new_x=XPos.LMARGIN, new_y=YPos.NEXT)
    pdf.set_font("Helvetica", "", 10)
    rows = [
        ("Date Recorded", exp.get("created_at", "-")),
        ("Module", exp.get("module", "-")),
        ("Engine", exp.get("engine", "-")),
        ("Dataset", exp.get("dataset_name", "-")),
        ("Task Type", exp.get("task_type", "-")),
        ("Architecture", exp.get("architecture", "-")),
        ("Activation", exp.get("activation", "-")),
        ("Optimizer", exp.get("optimizer", "-")),
    ]
    for k, v in rows:
        pdf.set_font("Helvetica", "B", 10)
        pdf.cell(48, 6, _safe_ascii(f"{k}:"), border=0)
        pdf.set_font("Helvetica", "", 10)
        pdf.cell(0, 6, _safe_ascii(v), new_x=XPos.LMARGIN, new_y=YPos.NEXT)

    pdf.ln(3)
    pdf.set_font("Helvetica", "B", 13)
    pdf.cell(0, 8, "2. Hyperparameters", new_x=XPos.LMARGIN, new_y=YPos.NEXT)
    pdf.set_font("Helvetica", "", 10)
    hparams = exp.get("hyperparameters", {})
    if hparams:
        hp_line = " | ".join(f"{k}={v}" for k, v in hparams.items())
        pdf.multi_cell(0, 6, _safe_ascii(hp_line))
    else:
        pdf.cell(0, 6, "Default configuration", new_x=XPos.LMARGIN, new_y=YPos.NEXT)

    pdf.ln(3)
    pdf.set_font("Helvetica", "B", 13)
    pdf.cell(0, 8, "3. Evaluation Metrics", new_x=XPos.LMARGIN, new_y=YPos.NEXT)
    pdf.set_font("Helvetica", "", 10)
    metrics = exp.get("metrics", {})
    for k, v in metrics.items():
        val_str = f"{v:.4f}" if isinstance(v, float) else str(v)
        pdf.cell(60, 6, _safe_ascii(f"- {k.upper()}: {val_str}"), new_x=XPos.LMARGIN, new_y=YPos.NEXT)

    tmp_files: List[str] = []
    try:
        curve_path = _render_training_plot_png(exp.get("history", {}), exp.get("task_type", "classification"))
        if curve_path:
            tmp_files.append(curve_path)
            pdf.ln(3)
            pdf.set_font("Helvetica", "B", 13)
            pdf.cell(0, 8, "4. Training & Validation Graphs", new_x=XPos.LMARGIN, new_y=YPos.NEXT)
            pdf.image(curve_path, w=180)

        cm_data = exp.get("confusion_matrix")
        if cm_data:
            cm_path = _render_cm_png(cm_data)
            if cm_path:
                tmp_files.append(cm_path)
                pdf.ln(3)
                pdf.set_font("Helvetica", "B", 13)
                pdf.cell(0, 8, "5. Confusion Matrix", new_x=XPos.LMARGIN, new_y=YPos.NEXT)
                pdf.image(cm_path, w=95)

        interp, concl = _interpret_experiment(exp)
        pdf.ln(4)
        pdf.set_font("Helvetica", "B", 13)
        pdf.cell(0, 8, "6. Result Interpretation & Conclusion", new_x=XPos.LMARGIN, new_y=YPos.NEXT)
        pdf.set_font("Helvetica", "", 10)
        pdf.multi_cell(0, 6, _safe_ascii(f"Interpretation: {interp}"))
        pdf.ln(2)
        pdf.multi_cell(0, 6, _safe_ascii(f"Conclusion: {concl}"))
        if exp.get("notes"):
            pdf.ln(2)
            pdf.multi_cell(0, 6, _safe_ascii(f"User Notes: {exp['notes']}"))

        pdf.ln(6)
        pdf.set_font("Helvetica", "I", 8)
        pdf.cell(0, 5, "Disclaimer: NeuroLab is for educational and research demonstrations only; not for clinical diagnosis.", new_x=XPos.LMARGIN, new_y=YPos.NEXT)

        out = pdf.output()
        return bytes(out) if isinstance(out, (bytes, bytearray)) else out.encode("latin-1")
    finally:
        for p in tmp_files:
            if os.path.exists(p):
                os.remove(p)
