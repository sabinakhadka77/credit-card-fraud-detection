"""
src/evaluation/validation.py

Honest model validation — the parts a single train/test split cannot give:

  * cross_validate_model()      stratified k-fold CV with mean +/- std, so the
                                 reported score isn't the luck of one split
                                 (a 20% test set of a 0.5%-fraud dataset holds
                                 only ~100 fraud cases; one split is noisy);
  * tune_hyperparameters()      randomized search over each model's PARAM_GRID,
                                 scored on PR-AUC (the right metric for
                                 imbalanced fraud data — not accuracy);
  * out_of_fold_probabilities() predictions for every TRAINING row from models
                                 that never saw that row, on the REAL class
                                 distribution — the honest data for choosing a
                                 decision threshold and fitting a calibrator
                                 without touching the untouched test set;
  * select_threshold()          the probability cut-off that maximises F1 (or
                                 F2, weighting recall) instead of a blind 0.5.

Leakage: every fold re-fits the scaler/encoder and (for SMOTE) the
oversampler on that fold's training part ONLY, using an imbalanced-learn
Pipeline. The test split is never used here.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional

import numpy as np
from sklearn.base import clone
from sklearn.metrics import precision_recall_curve
from sklearn.model_selection import RandomizedSearchCV, StratifiedKFold, cross_val_predict, cross_validate

from src.preprocessing.pipeline import PreparedData
from src.utils.logging_setup import get_logger

logger = get_logger()

DEFAULT_THRESHOLD = 0.5
# A decision threshold tuned on fewer fraud examples than this is mostly noise
# (with 3 fraud cases the "F1-optimal" cut-off degenerates to "flag everything"),
# so below this count select_threshold() keeps the default 0.5 instead.
MIN_POSITIVES_FOR_THRESHOLD = 10
CV_SCORING = {
    "precision": "precision",
    "recall": "recall",
    "f1": "f1",
    "roc_auc": "roc_auc",
    "pr_auc": "average_precision",
}


def _param_grid(model_key: str) -> dict:
    from src.models import decision_tree, logistic_regression, random_forest

    return {
        logistic_regression.MODEL_NAME: logistic_regression.PARAM_GRID,
        decision_tree.MODEL_NAME: decision_tree.PARAM_GRID,
        random_forest.MODEL_NAME: random_forest.PARAM_GRID,
    }[model_key]


def _factory(model_key: str):
    from src.models.trainer import MODEL_FACTORIES

    return MODEL_FACTORIES[model_key]


def usable_n_splits(y: np.ndarray, requested: int) -> int:
    """Stratified k-fold needs at least k members of every class. Returns the
    largest usable k <= requested, or 0 when there are too few minority
    examples (< 2) for any cross-validation to be meaningful."""
    y = np.asarray(y).astype(int)
    counts = np.bincount(y, minlength=2)
    minority = int(counts.min())
    return int(min(requested, minority)) if minority >= 2 else 0


def build_validation_pipeline(
    prepared: PreparedData,
    model_key: str,
    model_params: Optional[dict] = None,
    n_splits: int = 5,
    random_state: int = 42,
):
    """preprocess -> (SMOTE) -> classifier, as ONE estimator that can be
    cloned and re-fitted per fold. Mirrors exactly what prepare_dataset() +
    trainer do for the final model, just fold-safe."""
    from imblearn.over_sampling import SMOTE
    from imblearn.pipeline import Pipeline as ImbPipeline

    if prepared.X_train_features is None or prepared.y_train_original is None:
        raise ValueError(
            "This PreparedData has no un-resampled training frame (X_train_features); "
            "rebuild it with prepare_dataset() to use cross-validation/tuning."
        )

    class_weight = "balanced" if prepared.imbalance_method == "class_weight" else None
    estimator = _factory(model_key)(
        class_weight=class_weight, random_state=random_state, y_train=prepared.y_train_original,
        **(model_params or {}),
    )

    steps = [("prep", clone(prepared.preprocessor))]
    if prepared.imbalance_method == "smote":
        minority = int(np.bincount(prepared.y_train_original.astype(int), minlength=2).min())
        # smallest possible minority count inside one fold's training part
        per_fold_min = minority - int(np.ceil(minority / max(2, n_splits)))
        steps.append(("smote", SMOTE(k_neighbors=max(1, min(5, per_fold_min - 1)), random_state=random_state)))
    steps.append(("clf", estimator))
    return ImbPipeline(steps)


@dataclass
class CrossValidationResult:
    n_splits: int
    metrics: dict = field(default_factory=dict)  # {"f1": {"mean": .., "std": ..}, ...}

    def as_dict(self) -> dict:
        return {"n_splits": self.n_splits, "metrics": self.metrics}


def cross_validate_model(
    prepared: PreparedData,
    model_key: str,
    model_params: Optional[dict] = None,
    n_splits: int = 5,
    random_state: int = 42,
) -> Optional[CrossValidationResult]:
    """Stratified k-fold CV on the TRAINING split. Returns None (with a log
    line) when the data has too few fraud cases to fold."""
    y = prepared.y_train_original
    k = usable_n_splits(y, n_splits)
    if k < 2:
        logger.warning("Cross-validation skipped for %s: too few minority-class examples.", model_key)
        return None

    pipe = build_validation_pipeline(prepared, model_key, model_params, n_splits=k, random_state=random_state)
    cv = StratifiedKFold(n_splits=k, shuffle=True, random_state=random_state)
    scores = cross_validate(pipe, prepared.X_train_features, y, cv=cv, scoring=CV_SCORING, n_jobs=1, error_score="raise")

    metrics = {
        name: {"mean": float(np.mean(scores[f"test_{name}"])), "std": float(np.std(scores[f"test_{name}"]))}
        for name in CV_SCORING
    }
    logger.info(
        "Cross-validation (%d-fold) for %s: F1 %.3f +/- %.3f, PR-AUC %.3f +/- %.3f",
        k, model_key, metrics["f1"]["mean"], metrics["f1"]["std"], metrics["pr_auc"]["mean"], metrics["pr_auc"]["std"],
    )
    return CrossValidationResult(n_splits=k, metrics=metrics)


def tune_hyperparameters(
    prepared: PreparedData,
    model_key: str,
    n_iter: int = 8,
    n_splits: int = 3,
    random_state: int = 42,
) -> tuple[dict, Optional[float]]:
    """Randomized search over the model's PARAM_GRID, scored on PR-AUC.
    Returns (best_params, best_cv_score). Falls back to ({}, None) — i.e. the
    defaults — when there are too few fraud cases to cross-validate."""
    y = prepared.y_train_original
    k = usable_n_splits(y, n_splits)
    if k < 2:
        logger.warning("Hyperparameter tuning skipped for %s: too few minority-class examples.", model_key)
        return {}, None

    grid = _param_grid(model_key)
    n_combos = int(np.prod([len(v) for v in grid.values()]))
    pipe = build_validation_pipeline(prepared, model_key, None, n_splits=k, random_state=random_state)
    search = RandomizedSearchCV(
        pipe,
        param_distributions={f"clf__{name}": values for name, values in grid.items()},
        n_iter=min(n_iter, n_combos),
        scoring="average_precision",
        cv=StratifiedKFold(n_splits=k, shuffle=True, random_state=random_state),
        random_state=random_state,
        n_jobs=1,
        refit=False,
        error_score="raise",
    )
    search.fit(prepared.X_train_features, y)
    best = {name.replace("clf__", "", 1): value for name, value in search.best_params_.items()}
    logger.info("Tuned %s: best params %s (CV PR-AUC %.4f)", model_key, best, search.best_score_)
    return best, float(search.best_score_)


def out_of_fold_probabilities(
    prepared: PreparedData,
    model_key: str,
    model_params: Optional[dict] = None,
    n_splits: int = 5,
    random_state: int = 42,
) -> Optional[np.ndarray]:
    """Fraud probability for every training row, each predicted by a model
    that did not see it. None when there are too few minority examples."""
    y = prepared.y_train_original
    k = usable_n_splits(y, n_splits)
    if k < 2:
        return None
    pipe = build_validation_pipeline(prepared, model_key, model_params, n_splits=k, random_state=random_state)
    cv = StratifiedKFold(n_splits=k, shuffle=True, random_state=random_state)
    proba = cross_val_predict(pipe, prepared.X_train_features, y, cv=cv, method="predict_proba", n_jobs=1)
    return proba[:, 1]


@dataclass
class ThresholdChoice:
    threshold: float
    strategy: str
    score: float           # the F-score achieved at that threshold on the data it was chosen from
    precision: float
    recall: float

    def as_dict(self) -> dict:
        return {
            "threshold": self.threshold, "strategy": self.strategy, "score": self.score,
            "precision": self.precision, "recall": self.recall,
        }


def select_threshold(y_true: np.ndarray, y_proba: np.ndarray, strategy: str = "f1") -> ThresholdChoice:
    """The probability cut-off that maximises F1 (strategy="f1") or F2
    (strategy="f2", recall counts 4x as much as precision — closer to a
    bank's real preference, since a missed fraud usually costs more than a
    false alarm). Falls back to 0.5 when the data can't support a choice."""
    if strategy not in ("f1", "f2"):
        raise ValueError("strategy must be 'f1' or 'f2'.")
    beta2 = 1.0 if strategy == "f1" else 4.0

    y_true = np.asarray(y_true).astype(int)
    y_proba = np.asarray(y_proba, dtype=float)
    if len(np.unique(y_true)) < 2 or len(y_true) == 0:
        return ThresholdChoice(DEFAULT_THRESHOLD, "default", float("nan"), float("nan"), float("nan"))
    if int(y_true.sum()) < MIN_POSITIVES_FOR_THRESHOLD:
        logger.warning(
            "Threshold tuning skipped: only %d fraud example(s) (need >= %d for a meaningful cut-off); "
            "keeping the default %.2f.", int(y_true.sum()), MIN_POSITIVES_FOR_THRESHOLD, DEFAULT_THRESHOLD,
        )
        return ThresholdChoice(DEFAULT_THRESHOLD, "default (too few fraud examples)", float("nan"), float("nan"), float("nan"))

    precision, recall, thresholds = precision_recall_curve(y_true, y_proba)
    precision, recall = precision[:-1], recall[:-1]  # last point has no threshold
    denom = beta2 * precision + recall
    f = np.divide((1 + beta2) * precision * recall, denom, out=np.zeros_like(denom), where=denom > 0)
    if len(f) == 0 or not np.isfinite(f).any():
        return ThresholdChoice(DEFAULT_THRESHOLD, "default", float("nan"), float("nan"), float("nan"))

    best = np.flatnonzero(f == f.max())[-1]  # ties -> highest threshold (fewer false alarms)

    # Guard: if the best achievable F-score is no better than simply flagging
    # EVERY transaction (precision = fraud rate, recall = 1), the scores carry no
    # usable signal and "optimising" would just return a threshold of ~0.
    prevalence = float(y_true.mean())
    flag_everything = (1 + beta2) * prevalence / (beta2 * prevalence + 1.0)
    if f[best] <= flag_everything + 1e-9:
        return ThresholdChoice(DEFAULT_THRESHOLD, "default (scores carry no usable signal)", float(f[best]), float("nan"), float("nan"))

    threshold = float(np.clip(thresholds[best], 0.01, 0.99))
    return ThresholdChoice(threshold, strategy, float(f[best]), float(precision[best]), float(recall[best]))
