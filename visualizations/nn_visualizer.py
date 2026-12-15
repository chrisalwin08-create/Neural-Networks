"""Interactive Neural Network & Experiment Visualizations using Plotly."""

from __future__ import annotations

from typing import Any, Callable, Dict, List, Optional
import numpy as np
import plotly.graph_objects as go
from plotly.subplots import make_subplots


def _theme_colors(theme: str = "dark") -> Dict[str, str]:
    if theme == "light":
        return {
            "bg": "#F8FAFC",
            "card": "#FFFFFF",
            "text": "#0F172A",
            "muted": "#475569",
            "grid": "#E2E8F0",
            "template": "plotly_white",
            "pos": "#2563EB",
            "neg": "#E11D48",
            "grad": "#7C3AED",
        }
    return {
        "bg": "#0B1020",
        "card": "#151F35",
        "text": "#F1F5F9",
        "muted": "#94A3B8",
        "grid": "#23304C",
        "template": "plotly_dark",
        "pos": "#38BDF8",
        "neg": "#F43F5E",
        "grad": "#A855F7",
    }


def build_network_graph(
    layer_dims: List[int],
    weights: Optional[List[np.ndarray]] = None,
    biases: Optional[List[np.ndarray]] = None,
    activations: Optional[List[np.ndarray]] = None,
    grad_dW: Optional[List[Optional[np.ndarray]]] = None,
    dropout_masks: Optional[List[Optional[np.ndarray]]] = None,
    mode: str = "architecture",
    theme: str = "dark",
    max_neurons_per_layer: int = 10,
) -> go.Figure:
    """Build an interactive Plotly neural network diagram reflecting real weights, activations, gradients, or dropout.

    mode: 'architecture', 'forward', 'backward', or 'dropout'
    """
    c = _theme_colors(theme)
    fig = go.Figure()

    num_layers = len(layer_dims)
    displayed_counts = [min(d, max_neurons_per_layer) for d in layer_dims]

    # Compute (x, y) positions per displayed node
    positions: List[List[tuple]] = []
    for l_idx, count in enumerate(displayed_counts):
        x = float(l_idx)
        ys = np.linspace(-(count - 1) / 2.0, (count - 1) / 2.0, count) if count > 1 else np.array([0.0])
        positions.append([(x, float(y)) for y in ys])

    # Determine edge scaling
    edge_traces: List[go.Scatter] = []
    for l_idx in range(num_layers - 1):
        W = weights[l_idx] if weights and l_idx < len(weights) else None
        dW = grad_dW[l_idx] if grad_dW and l_idx < len(grad_dW) else None

        max_mag = 1.0
        if mode == "backward" and dW is not None:
            max_mag = max(float(np.max(np.abs(dW))), 1e-6)
        elif W is not None:
            max_mag = max(float(np.max(np.abs(W))), 1e-6)

        for i in range(displayed_counts[l_idx]):
            x0, y0 = positions[l_idx][i]
            for j in range(displayed_counts[l_idx + 1]):
                x1, y1 = positions[l_idx + 1][j]
                w_val = float(W[i, j]) if (W is not None and i < W.shape[0] and j < W.shape[1]) else 0.0
                g_val = float(dW[i, j]) if (dW is not None and i < dW.shape[0] and j < dW.shape[1]) else 0.0

                # Check if either endpoint is dropped in dropout mode
                dropped_edge = False
                if mode == "dropout" and dropout_masks:
                    if l_idx > 0 and dropout_masks[l_idx - 1] is not None:
                        m_src = dropout_masks[l_idx - 1][0, i] if i < dropout_masks[l_idx - 1].shape[1] else 1.0
                        if m_src == 0.0:
                            dropped_edge = True
                    if l_idx < num_layers - 2 and dropout_masks[l_idx] is not None:
                        m_dst = dropout_masks[l_idx][0, j] if j < dropout_masks[l_idx].shape[1] else 1.0
                        if m_dst == 0.0:
                            dropped_edge = True

                if dropped_edge:
                    color = "rgba(148, 163, 184, 0.12)"
                    width = 0.7
                    dash = "dot"
                elif mode == "backward" and dW is not None:
                    norm_g = min(abs(g_val) / max_mag, 1.0)
                    alpha = 0.2 + 0.75 * norm_g
                    color = f"rgba(168, 85, 247, {alpha:.2f})"
                    width = 0.8 + 3.6 * norm_g
                    dash = "solid"
                else:
                    norm_w = min(abs(w_val) / max_mag, 1.0) if W is not None else 0.35
                    alpha = 0.18 + 0.72 * norm_w
                    if w_val >= 0:
                        color = f"rgba(56, 189, 248, {alpha:.2f})"
                    else:
                        color = f"rgba(244, 63, 94, {alpha:.2f})"
                    width = 0.8 + 3.2 * norm_w
                    dash = "solid"

                edge_traces.append(
                    go.Scatter(
                        x=[x0, x1],
                        y=[y0, y1],
                        mode="lines",
                        line=dict(color=color, width=width, dash=dash),
                        hoverinfo="text",
                        text=f"L{l_idx}→L{l_idx+1} [{i}→{j}]<br>Weight: {w_val:+.4f}<br>Grad |dW|: {abs(g_val):.5f}",
                        showlegend=False,
                    )
                )

    for tr in edge_traces:
        fig.add_trace(tr)

    # Nodes
    node_x, node_y, node_color, node_text, node_hover, node_symbol = [], [], [], [], [], []
    for l_idx, count in enumerate(displayed_counts):
        if l_idx == 0:
            layer_label = "Input"
        elif l_idx == num_layers - 1:
            layer_label = "Output"
        else:
            layer_label = f"Hidden {l_idx}"

        act_vec = activations[l_idx][0] if (activations and l_idx < len(activations)) else None
        bias_vec = biases[l_idx - 1][0] if (biases and l_idx > 0 and l_idx - 1 < len(biases)) else None
        dmask = (
            dropout_masks[l_idx - 1][0]
            if (dropout_masks and 0 < l_idx < num_layers - 1 and dropout_masks[l_idx - 1] is not None)
            else None
        )

        for n_idx in range(count):
            x, y = positions[l_idx][n_idx]
            node_x.append(x)
            node_y.append(y)

            a_val = float(act_vec[n_idx]) if (act_vec is not None and n_idx < len(act_vec)) else None
            b_val = float(bias_vec[n_idx]) if (bias_vec is not None and n_idx < len(bias_vec)) else None
            is_dropped = dmask is not None and n_idx < len(dmask) and dmask[n_idx] == 0.0

            if mode == "dropout" and is_dropped:
                node_color.append("#EF4444")
                node_symbol.append("x")
                node_text.append("OFF")
            elif mode == "forward" and a_val is not None:
                node_color.append("#10B981" if a_val > 0.05 else ("#F59E0B" if a_val < -0.05 else "#64748B"))
                node_symbol.append("circle")
                node_text.append(f"{a_val:.2f}")
            elif mode == "backward" and l_idx > 0:
                node_color.append(c["grad"])
                node_symbol.append("circle")
                node_text.append(f"L{l_idx}")
            else:
                if l_idx == 0:
                    node_color.append("#38BDF8")
                elif l_idx == num_layers - 1:
                    node_color.append("#10B981")
                else:
                    node_color.append("#8B5CF6")
                node_symbol.append("circle")
                node_text.append(f"{a_val:.2f}" if (a_val is not None and mode == "forward") else "")

            hover_parts = [f"<b>{layer_label} Neuron {n_idx}</b>"]
            if b_val is not None:
                hover_parts.append(f"Bias: {b_val:+.4f}")
            if a_val is not None:
                hover_parts.append(f"Activation: {a_val:.4f}")
            if is_dropped:
                hover_parts.append("Status: DROPPED (Masked = 0)")
            node_hover.append("<br>".join(hover_parts))

    fig.add_trace(
        go.Scatter(
            x=node_x,
            y=node_y,
            mode="markers+text",
            marker=dict(
                size=26,
                color=node_color,
                symbol=node_symbol,
                line=dict(width=2, color="#FFFFFF" if theme == "dark" else "#0F172A"),
            ),
            text=node_text,
            textposition="middle center",
            textfont=dict(size=9, color="#FFFFFF"),
            hoverinfo="text",
            hovertext=node_hover,
            showlegend=False,
        )
    )

    # Layer column labels
    annotations = []
    max_y = max((max(p[1] for p in layer_pos) for layer_pos in positions), default=1.0)
    for l_idx, full_dim in enumerate(layer_dims):
        lbl = "Input" if l_idx == 0 else ("Output" if l_idx == num_layers - 1 else f"Hidden {l_idx}")
        suffix = f" (showing {displayed_counts[l_idx]}/{full_dim})" if full_dim > max_neurons_per_layer else f" ({full_dim})"
        annotations.append(
            dict(
                x=float(l_idx),
                y=max_y + 0.9,
                text=f"<b>{lbl}</b><br><span style='font-size:11px'>{suffix}</span>",
                showarrow=False,
                font=dict(color=c["text"], size=12),
            )
        )

    fig.update_layout(
        template=c["template"],
        paper_bgcolor=c["bg"],
        plot_bgcolor=c["bg"],
        height=460,
        margin=dict(l=20, r=20, t=55, b=20),
        annotations=annotations,
        xaxis=dict(showgrid=False, zeroline=False, showticklabels=False, range=[-0.6, num_layers - 0.4]),
        yaxis=dict(showgrid=False, zeroline=False, showticklabels=False),
        title=dict(text=f"Interactive Neural Network Graph — {mode.title()} View", x=0.02),
    )
    return fig


def plot_training_curves(
    history: Dict[str, List[Any]],
    metric_label: str = "Accuracy",
    theme: str = "dark",
) -> go.Figure:
    """Create side-by-side Plotly Loss and Metric curves."""
    c = _theme_colors(theme)
    epochs = history.get("epoch", list(range(1, len(history.get("train_loss", [])) + 1)))

    fig = make_subplots(rows=1, cols=2, subplot_titles=("Loss Curve", f"{metric_label} Curve"))

    fig.add_trace(
        go.Scatter(x=epochs, y=history.get("train_loss", []), mode="lines", name="Train Loss", line=dict(color="#38BDF8", width=2.5)),
        row=1,
        col=1,
    )
    if history.get("val_loss"):
        fig.add_trace(
            go.Scatter(x=epochs, y=history["val_loss"], mode="lines", name="Val Loss", line=dict(color="#F43F5E", width=2.5, dash="dash")),
            row=1,
            col=1,
        )

    if history.get("train_metric"):
        fig.add_trace(
            go.Scatter(x=epochs, y=history["train_metric"], mode="lines", name=f"Train {metric_label}", line=dict(color="#10B981", width=2.5)),
            row=1,
            col=2,
        )
    if history.get("val_metric"):
        fig.add_trace(
            go.Scatter(x=epochs, y=history["val_metric"], mode="lines", name=f"Val {metric_label}", line=dict(color="#A855F7", width=2.5, dash="dash")),
            row=1,
            col=2,
        )

    fig.update_layout(
        template=c["template"],
        paper_bgcolor=c["bg"],
        plot_bgcolor=c["card"],
        height=370,
        margin=dict(l=40, r=20, t=55, b=40),
        legend=dict(orientation="h", yanchor="bottom", y=-0.25, x=0.1),
    )
    fig.update_xaxes(title_text="Epoch", gridcolor=c["grid"])
    fig.update_yaxes(gridcolor=c["grid"])
    return fig


def plot_confusion_matrix(
    cm: np.ndarray,
    class_names: Optional[List[str]] = None,
    theme: str = "dark",
) -> go.Figure:
    """Plot annotated confusion matrix heatmap."""
    c = _theme_colors(theme)
    n = cm.shape[0]
    labels = class_names if (class_names and len(class_names) == n) else [f"Class {i}" for i in range(n)]

    fig = go.Figure(
        data=go.Heatmap(
            z=cm,
            x=labels,
            y=labels,
            colorscale="Blues",
            text=cm,
            texttemplate="%{text}",
            textfont={"size": 14},
            hoverongaps=False,
        )
    )
    fig.update_layout(
        template=c["template"],
        paper_bgcolor=c["bg"],
        plot_bgcolor=c["card"],
        height=360,
        title="Confusion Matrix",
        xaxis_title="Predicted Label",
        yaxis_title="True Label",
        yaxis=dict(autorange="reversed"),
        margin=dict(l=40, r=20, t=50, b=40),
    )
    return fig


def plot_decision_boundary_2d(
    predict_fn: Callable[[np.ndarray], np.ndarray],
    X: np.ndarray,
    y: np.ndarray,
    title: str = "2D Decision Boundary",
    theme: str = "dark",
) -> go.Figure:
    """Visualize 2D decision regions for classification models."""
    c = _theme_colors(theme)
    x_min, x_max = float(X[:, 0].min()) - 0.5, float(X[:, 0].max()) + 0.5
    y_min, y_max = float(X[:, 1].min()) - 0.5, float(X[:, 1].max()) + 0.5
    xx, yy = np.meshgrid(np.linspace(x_min, x_max, 90), np.linspace(y_min, y_max, 90))
    grid = np.c_[xx.ravel(), yy.ravel()]
    zz = np.asarray(predict_fn(grid), dtype=float).reshape(xx.shape)

    fig = go.Figure()
    fig.add_trace(
        go.Contour(
            x=np.linspace(x_min, x_max, 90),
            y=np.linspace(y_min, y_max, 90),
            z=zz,
            colorscale="RdBu",
            opacity=0.45,
            showscale=False,
            contours=dict(showlines=True),
        )
    )

    palette = ["#38BDF8", "#F43F5E", "#10B981", "#F59E0B", "#A855F7"]
    for cls_val in np.unique(y):
        mask = y == cls_val
        fig.add_trace(
            go.Scatter(
                x=X[mask, 0],
                y=X[mask, 1],
                mode="markers",
                name=f"Class {int(cls_val)}",
                marker=dict(
                    size=8,
                    color=palette[int(cls_val) % len(palette)],
                    line=dict(width=1, color="#FFFFFF"),
                ),
            )
        )

    fig.update_layout(
        template=c["template"],
        paper_bgcolor=c["bg"],
        plot_bgcolor=c["card"],
        height=400,
        title=title,
        xaxis_title="Feature 1",
        yaxis_title="Feature 2",
        margin=dict(l=40, r=20, t=50, b=40),
    )
    return fig
