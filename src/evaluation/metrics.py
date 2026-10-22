"""
src/evaluation/metrics.py

Real, dynamically computed classification metrics (Section 19/42 — never
fabricated). Used by src/models/trainer.py to populate model_training_runs
right after training, and reused as-is by the full Model Evaluation screen
in Phase 6 so there is one definition of "how a model's performance is
computed", not one per screen.
"""

from __future__ import annotations

from dataclasses import dataclass, asdict

import numpy as np
from sklearn.calibration import calibration_curve
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    brier_score_loss,
    confusion_matrix,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)


@dataclass
class ClassificationMetrics:
    accuracy: float
    precision: float
    recall: float
    f1_score: float
    roc_auc: float
    pr_auc: float
    true_negatives: int
    false_positives: int
    false_negatives: int
    true_positives: int
    false_positive_rate: float = 0.0
    false_negative_rate: float = 0.0
    # Mean squared error of the predicted probabilities (lower is better; a
    # model that always says the base rate scores ~ base_rate * (1 - base_rate)).
    # Default keeps metas saved by earlier versions loadable.
    brier_score: float = float("nan")

    def as_dict(self) -> dict:
        return asdict(self)

    def accuracy_caveat(self) -> str:
        """Section 19's required discussion point: WHY accuracy alone is
        misleading for fraud detection. Fraud datasets are heavily
        imbalanced (often ~99%+ legitimate), so a model that predicts
        "not fraud" for every single transaction can still score a very
        high accuracy while catching zero fraud (recall = 0). Precision,
        recall, F1, and PR-AUC are reported alongside accuracy for exactly
        this reason, and should be weighted more heavily than accuracy
        when comparing models for this project."""
        return (
            "Accuracy alone is misleading here: with a heavily imbalanced "
            "fraud/legitimate split, a model that always predicts "
            "\"legitimate\" can score a high accuracy while catching zero "
            "fraud. Precision, Recall, F1, and PR-AUC — not accuracy — are "
            "the metrics that should drive model selection for this project."
        )


def compute_classification_metrics(
    y_true: np.ndarray, y_pred: np.ndarray, y_proba: np.ndarray
) -> ClassificationMetrics:
    """y_proba is the predicted probability of the POSITIVE (fraud) class.

    Section 19 emphasizes precision/recall/F1/PR-AUC/ROC-AUC over raw
    accuracy for this imbalanced problem — all are computed here, and the
    caller decides how to weight them (e.g. best-model-by-F1 in Section 20A).
    """
    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)
    y_proba = np.asarray(y_proba)

    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    false_positive_rate = float(fp) / (fp + tn) if (fp + tn) > 0 else 0.0
    false_negative_rate = float(fn) / (fn + tp) if (fn + tp) > 0 else 0.0

    # ROC-AUC/PR-AUC are undefined when the evaluation set has only one
    # class present (can happen on tiny test slices) — guard rather than
    # letting sklearn raise and crash the training screen.
    has_both_classes = len(np.unique(y_true)) == 2
    roc_auc = float(roc_auc_score(y_true, y_proba)) if has_both_classes else float("nan")
    pr_auc = float(average_precision_score(y_true, y_proba)) if has_both_classes else float("nan")

    return ClassificationMetrics(
        accuracy=float(accuracy_score(y_true, y_pred)),
        precision=float(precision_score(y_true, y_pred, zero_division=0)),
        recall=float(recall_score(y_true, y_pred, zero_division=0)),
        f1_score=float(f1_score(y_true, y_pred, zero_division=0)),
        roc_auc=roc_auc,
        pr_auc=pr_auc,
        true_negatives=int(tn),
        false_positives=int(fp),
        false_negatives=int(fn),
        true_positives=int(tp),
        false_positive_rate=false_positive_rate,
        false_negative_rate=false_negative_rate,
        brier_score=float(brier_score_loss(y_true, np.clip(y_proba, 0.0, 1.0))),
    )


def roc_curve_data(y_true: np.ndarray, y_proba: np.ndarray) -> dict:
    """Points for plotting a ROC curve (Section 19), plus the AUC used as
    the curve's title/legend value. Returns None-valued arrays if the
    evaluation set has only one class (undefined for ROC)."""
    y_true = np.asarray(y_true)
    y_proba = np.asarray(y_proba)
    if len(np.unique(y_true)) < 2:
        return {"fpr": [], "tpr": [], "thresholds": [], "auc": float("nan")}

    fpr, tpr, thresholds = roc_curve(y_true, y_proba)
    return {
        "fpr": fpr.tolist(),
        "tpr": tpr.tolist(),
        "thresholds": thresholds.tolist(),
        "auc": float(roc_auc_score(y_true, y_proba)),
    }


def pr_curve_data(y_true: np.ndarray, y_proba: np.ndarray) -> dict:
    """Points for plotting a Precision-Recall curve (Section 19) — the more
    informative curve for an imbalanced problem like fraud detection."""
    y_true = np.asarray(y_true)
    y_proba = np.asarray(y_proba)
    if len(np.unique(y_true)) < 2:
        return {"precision": [], "recall": [], "thresholds": [], "auc": float("nan")}

    precision, recall, thresholds = precision_recall_curve(y_true, y_proba)
    return {
        "precision": precision.tolist(),
        "recall": recall.tolist(),
        "thresholds": thresholds.tolist(),
        "auc": float(average_precision_score(y_true, y_proba)),
    }


def calibration_curve_data(y_true: np.ndarray, y_proba: np.ndarray, n_bins: int = 10) -> dict:
    """Reliability-diagram points: for each probability bin, the mean predicted
    probability vs the actual fraction of fraud. A calibrated model lies on
    the diagonal. Quantile bins are used because fraud probabilities pile up
    near zero on an imbalanced dataset. Empty when only one class is present."""
    y_true = np.asarray(y_true)
    y_proba = np.clip(np.asarray(y_proba, dtype=float), 0.0, 1.0)
    if len(np.unique(y_true)) < 2:
        return {"prob_pred": [], "prob_true": []}
    try:
        frac_pos, mean_pred = calibration_curve(y_true, y_proba, n_bins=n_bins, strategy="quantile")
    except ValueError:
        return {"prob_pred": [], "prob_true": []}
    return {"prob_pred": mean_pred.tolist(), "prob_true": frac_pos.tolist()}


def downsample_curve(xs, ys, max_points: int = 200) -> tuple[list, list]:
    """Thin a long curve to at most `max_points` evenly spaced points, always
    keeping the first and last, so it can be stored in the meta JSON without
    bloating it (a 20,000-row test set yields thousands of ROC points)."""
    xs = list(xs)
    ys = list(ys)
    if len(xs) <= max_points:
        return [float(x) for x in xs], [float(y) for y in ys]
    idx = np.unique(np.linspace(0, len(xs) - 1, max_points).round().astype(int))
    return [float(xs[i]) for i in idx], [float(ys[i]) for i in idx]


def build_curve_bundle(y_true: np.ndarray, y_proba: np.ndarray, max_points: int = 200) -> dict:
    """Everything the Model Evaluation screen needs to draw REAL ROC, PR and
    calibration curves, computed from the actual test-set probabilities and
    stored (downsampled) next to the model — this is what the earlier
    'curves are not persisted' limitation was missing."""
    roc = roc_curve_data(y_true, y_proba)
    pr = pr_curve_data(y_true, y_proba)
    cal = calibration_curve_data(y_true, y_proba)
    fpr, tpr = downsample_curve(roc["fpr"], roc["tpr"], max_points)
    rec, prec = downsample_curve(pr["recall"], pr["precision"], max_points)
    return {
        "roc": {"fpr": fpr, "tpr": tpr, "auc": roc["auc"]},
        "pr": {"recall": rec, "precision": prec, "auc": pr["auc"]},
        "calibration": cal,
        "n_test": int(len(np.asarray(y_true))),
        "n_test_fraud": int(np.asarray(y_true).sum()),
    }
