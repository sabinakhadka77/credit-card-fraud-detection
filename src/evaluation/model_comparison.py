"""
src/evaluation/model_comparison.py

Cross-model comparison for the Model Evaluation screen (Section 19) and the
Dashboard's "Model performance comparison" chart (Section 29):
  - tabulate metrics across models
  - select the best model WITHOUT relying on accuracy alone (Section 19)
  - feature importance for tree-based models / coefficients for linear ones
  - overlaid ROC/PR curves and a metric comparison bar chart
"""

from __future__ import annotations

from typing import Iterable, Optional

import matplotlib

matplotlib.use("Agg")

import numpy as np
import pandas as pd
from matplotlib.figure import Figure

from src.evaluation.metrics import ClassificationMetrics

# Ranked in the order Section 19 wants weighted for an imbalanced problem —
# accuracy is deliberately NOT the tiebreaker used by select_best_model().
RANKING_METRICS = ("f1_score", "pr_auc", "roc_auc", "recall", "precision")


def build_comparison_table(results: dict[str, ClassificationMetrics]) -> pd.DataFrame:
    """results: {model_name: ClassificationMetrics}. Returns a DataFrame,
    one row per model, real computed values only (Section 42)."""
    rows = []
    for model_name, metrics in results.items():
        row = {"model_name": model_name, **metrics.as_dict()}
        rows.append(row)
    df = pd.DataFrame(rows)
    if not df.empty:
        df = df.sort_values("f1_score", ascending=False).reset_index(drop=True)
    return df


def select_best_model(
    results: dict[str, ClassificationMetrics], primary_metric: str = "f1_score"
) -> Optional[str]:
    """Best model by F1 (default) — never by accuracy alone (Section 19).
    Falls back through RANKING_METRICS if there's a tie or NaNs."""
    if not results:
        return None

    def sort_key(item):
        _name, m = item
        d = m.as_dict()
        ordered_metrics = [primary_metric] + [mm for mm in RANKING_METRICS if mm != primary_metric]
        return tuple(
            (d[metric] if not (isinstance(d[metric], float) and np.isnan(d[metric])) else -1)
            for metric in ordered_metrics
        )

    best_name, _ = max(results.items(), key=sort_key)
    return best_name


def _clean_feature_name(name: str) -> str:
    for prefix in ("num__", "cat__"):
        if name.startswith(prefix):
            return name[len(prefix):]
    return name


def get_feature_importance(model, feature_names: list[str], top_n: int = 15) -> Optional[list[tuple[str, float]]]:
    """Feature importance for tree-based models (feature_importances_) or
    coefficient magnitude for linear models (coef_). Returns None if the
    model exposes neither — Section 33 says only display an indicator that
    is actually calculated, never invent one."""
    if hasattr(model, "feature_importances_"):
        importances = np.asarray(model.feature_importances_)
    elif hasattr(model, "coef_"):
        importances = np.abs(np.asarray(model.coef_).ravel())
    else:
        return None

    if len(importances) != len(feature_names):
        return None  # mismatched lengths -> don't guess at pairing, just decline

    pairs = sorted(
        zip((_clean_feature_name(n) for n in feature_names), importances.tolist()),
        key=lambda p: p[1],
        reverse=True,
    )
    return pairs[:top_n]


def feature_importance_figure(
    model, feature_names: list[str], model_display_name: str = "", top_n: int = 15
) -> Optional[Figure]:
    pairs = get_feature_importance(model, feature_names, top_n=top_n)
    if not pairs:
        return None

    names, values = zip(*reversed(pairs))  # reversed so the largest bar is on top
    fig = Figure(figsize=(6, max(3, 0.35 * len(names))))
    ax = fig.add_subplot(111)
    ax.barh(names, values, color="#2563eb")
    ax.set_xlabel("Importance")
    title = f"Feature Importance — {model_display_name}" if model_display_name else "Feature Importance"
    ax.set_title(title)
    fig.tight_layout()
    return fig


def roc_curve_comparison_figure(curve_data_by_model: dict[str, dict]) -> Figure:
    """curve_data_by_model: {model_name: roc_curve_data(...) output}."""
    fig = Figure(figsize=(6, 5))
    ax = fig.add_subplot(111)
    for model_name, data in curve_data_by_model.items():
        if not data["fpr"]:
            continue
        ax.plot(data["fpr"], data["tpr"], label=f"{model_name} (AUC={data['auc']:.3f})")
    ax.plot([0, 1], [0, 1], linestyle="--", color="gray", label="Random")
    ax.set_xlabel("False Positive Rate")
    ax.set_ylabel("True Positive Rate")
    ax.set_title("ROC Curve Comparison")
    ax.legend(loc="lower right", fontsize=8)
    fig.tight_layout()
    return fig


def pr_curve_comparison_figure(curve_data_by_model: dict[str, dict]) -> Figure:
    """curve_data_by_model: {model_name: pr_curve_data(...) output}."""
    fig = Figure(figsize=(6, 5))
    ax = fig.add_subplot(111)
    for model_name, data in curve_data_by_model.items():
        if not data["recall"]:
            continue
        ax.plot(data["recall"], data["precision"], label=f"{model_name} (AUC={data['auc']:.3f})")
    ax.set_xlabel("Recall")
    ax.set_ylabel("Precision")
    ax.set_title("Precision-Recall Curve Comparison")
    ax.legend(loc="lower left", fontsize=8)
    fig.tight_layout()
    return fig


def calibration_curve_figure(calibration_by_model: dict[str, dict]) -> Figure:
    """Reliability diagram. calibration_by_model: {model_name: {"prob_pred": [...],
    "prob_true": [...]}} (from metrics.calibration_curve_data). A calibrated
    model lies on the dashed diagonal: when it says 30%, ~30% of those
    transactions really are fraud. Quantile bins, so probabilities crowded near
    zero (the norm on imbalanced data) still get resolved."""
    fig = Figure(figsize=(6, 5))
    ax = fig.add_subplot(111)
    drew = False
    for model_name, data in calibration_by_model.items():
        if not data or not data.get("prob_pred"):
            continue
        ax.plot(data["prob_pred"], data["prob_true"], marker="o", label=model_name)
        drew = True
    ax.plot([0, 1], [0, 1], linestyle="--", color="gray", label="Perfectly calibrated")
    ax.set_xlabel("Predicted fraud probability")
    ax.set_ylabel("Actual fraction of fraud")
    ax.set_title("Calibration (reliability) curve" if drew else "Calibration curve — not available")
    ax.legend(loc="upper left", fontsize=8)
    fig.tight_layout()
    return fig


def cv_summary_rows(cross_validation: Optional[dict]) -> Optional[dict]:
    """Flatten a stored `cross_validation` block ({"n_splits", "metrics": {name:
    {"mean","std"}}}) into display strings, or None when the run had no CV."""
    if not cross_validation or not cross_validation.get("metrics"):
        return None
    out = {"folds": str(cross_validation.get("n_splits", "?"))}
    for key in ("f1", "precision", "recall", "pr_auc", "roc_auc"):
        m = cross_validation["metrics"].get(key)
        out[key] = f"{m['mean']:.3f} ± {m['std']:.3f}" if m else "—"
    return out


def metric_comparison_bar_chart(
    comparison_df: pd.DataFrame,
    metrics: Iterable[str] = ("precision", "recall", "f1_score", "roc_auc"),
) -> Figure:
    """Grouped bar chart across models for the given metrics — the
    Dashboard's 'Model performance comparison' chart (Section 29)."""
    metrics = list(metrics)
    fig = Figure(figsize=(7, 4))
    ax = fig.add_subplot(111)
    x = np.arange(len(comparison_df))
    width = 0.8 / max(1, len(metrics))

    for i, metric in enumerate(metrics):
        ax.bar(x + i * width, comparison_df[metric], width=width, label=metric)

    ax.set_xticks(x + width * (len(metrics) - 1) / 2)
    ax.set_xticklabels(comparison_df["model_name"], rotation=20, ha="right")
    ax.set_ylim(0, 1.05)
    ax.set_title("Model Performance Comparison")
    ax.legend(fontsize=8)
    fig.tight_layout()
    return fig
