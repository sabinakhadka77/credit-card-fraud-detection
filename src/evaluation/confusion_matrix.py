"""
src/evaluation/confusion_matrix.py

Confusion matrix computation and rendering (Section 19). The figure
returned by confusion_matrix_figure() is a plain matplotlib Figure — Phase
10 embeds it in PySide6 via FigureCanvasQTAgg, and Phase 32 (Reports)
saves it into the PDF model evaluation report. One function, two callers,
no duplicated plotting code.
"""

from __future__ import annotations

import matplotlib

matplotlib.use("Agg")  # headless-safe default; PySide6 embedding overrides this per-canvas

import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns
from matplotlib.figure import Figure
from sklearn.metrics import confusion_matrix as sk_confusion_matrix


def build_confusion_matrix(y_true: np.ndarray, y_pred: np.ndarray) -> dict:
    """Real confusion matrix computed from actual predictions (Section 42)."""
    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)
    matrix = sk_confusion_matrix(y_true, y_pred, labels=[0, 1])
    tn, fp, fn, tp = matrix.ravel()
    return {
        "matrix": matrix.tolist(),
        "labels": ["Legitimate (0)", "Fraud (1)"],
        "true_negatives": int(tn),
        "false_positives": int(fp),
        "false_negatives": int(fn),
        "true_positives": int(tp),
        "false_positive_rate": float(fp) / (fp + tn) if (fp + tn) > 0 else 0.0,
        "false_negative_rate": float(fn) / (fn + tp) if (fn + tp) > 0 else 0.0,
    }


def confusion_matrix_figure(
    y_true: np.ndarray, y_pred: np.ndarray, model_display_name: str = ""
) -> Figure:
    """A heatmap Figure for the given predictions — real counts, not a
    mock-up. Caller owns the Figure (embed it or save it; this function
    does not call plt.show())."""
    cm_data = build_confusion_matrix(y_true, y_pred)
    matrix = np.array(cm_data["matrix"])

    fig, ax = plt.subplots(figsize=(5, 4))
    sns.heatmap(
        matrix,
        annot=True,
        fmt="d",
        cmap="Blues",
        xticklabels=cm_data["labels"],
        yticklabels=cm_data["labels"],
        cbar=False,
        ax=ax,
    )
    ax.set_xlabel("Predicted")
    ax.set_ylabel("Actual")
    title = f"Confusion Matrix — {model_display_name}" if model_display_name else "Confusion Matrix"
    ax.set_title(title)
    fig.tight_layout()
    return fig
