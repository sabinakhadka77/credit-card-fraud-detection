"""
src/models/trainer.py

Orchestrates training for the three required models (Section 17/18):
build -> (optionally tune) -> fit -> (optionally calibrate + pick a decision
threshold from out-of-fold predictions) -> evaluate ONCE on the untouched
test set -> save the model bundled with its preprocessing artifacts
(Section 17A) -> record the run in model_training_runs (Section 18).

Two modes, controlled by TrainingOptions:

  * default (all options off)  one fit, default 0.5 threshold — fast; what the
                               unit tests use.
  * TrainingOptions.thorough() stratified k-fold cross-validation, randomized
                               hyperparameter search, probability calibration
                               and an F1-optimal decision threshold. The test
                               set is still touched exactly once, at the end.

Artifact rules (see also src/models/predictor.py):
  * every run gets a permanent versioned file (never overwritten);
  * ONLY a model trained on the live-inference 'bank_transactions' schema is
    copied onto the fixed "active" path and marked active. A model trained on
    a public evaluation dataset (creditcard / engineered_transactions) is kept
    as a versioned artifact for the Model Evaluation screen but can never
    replace the live model — previously it silently did, which broke live
    detection until the demo dataset was retrained;
  * each artifact's SHA-256 is written into its meta JSON and re-checked when
    the model is loaded (detects corrupted / swapped files).

Used directly by the Model Training screen (Phase 10) and by tests
(Section 38).
"""

from __future__ import annotations

import hashlib
import json
import shutil
import time
from dataclasses import dataclass, field
from typing import Optional

import joblib
import numpy as np

from config.settings import model_meta_path, model_path, model_versioned_meta_path, model_versioned_path
from src.database import crud
from src.evaluation.metrics import ClassificationMetrics, build_curve_bundle, compute_classification_metrics
from src.evaluation.validation import (
    DEFAULT_THRESHOLD,
    ThresholdChoice,
    cross_validate_model,
    out_of_fold_probabilities,
    select_threshold,
    tune_hyperparameters,
)
from src.models import decision_tree, logistic_regression, random_forest
from src.models.calibration import CalibratedModel, ScoreCalibrator, choose_calibration_method
from src.preprocessing.pipeline import PreparedData
from src.utils.logging_setup import get_logger

logger = get_logger()

# Exactly three models, per project scope (Logistic Regression baseline,
# Decision Tree, Random Forest). XGBoost was removed entirely — see
# config/settings.py IMPLEMENTED_MODELS.
MODEL_FACTORIES = {
    logistic_regression.MODEL_NAME: logistic_regression.build_model,
    decision_tree.MODEL_NAME: decision_tree.build_model,
    random_forest.MODEL_NAME: random_forest.build_model,
}

DISPLAY_NAMES = {
    logistic_regression.MODEL_NAME: logistic_regression.DISPLAY_NAME,
    decision_tree.MODEL_NAME: decision_tree.DISPLAY_NAME,
    random_forest.MODEL_NAME: random_forest.DISPLAY_NAME,
}


# The one dataset schema whose models may serve live predictions (Section 41).
LIVE_SCHEMA = "bank_transactions"


@dataclass
class TrainingOptions:
    """What to do beyond a plain single fit. All off = the fast legacy path."""

    cross_validate: bool = False        # stratified k-fold CV on the training split
    tune: bool = False                  # randomized hyperparameter search (PR-AUC)
    calibrate: bool = False             # fit a probability calibrator on out-of-fold scores
    optimise_threshold: bool = False    # choose the decision threshold from out-of-fold scores
    threshold_strategy: str = "f1"      # "f1" or "f2" (recall-weighted)
    cv_folds: int = 5
    tune_iterations: int = 8

    @classmethod
    def thorough(cls, tune: bool = False) -> "TrainingOptions":
        """The recommended setting for the real demo/report. Hyperparameter
        tuning is separate because it multiplies training time."""
        return cls(cross_validate=True, tune=tune, calibrate=True, optimise_threshold=True)

    def as_dict(self) -> dict:
        return {
            "cross_validate": self.cross_validate, "tune": self.tune, "calibrate": self.calibrate,
            "optimise_threshold": self.optimise_threshold, "threshold_strategy": self.threshold_strategy,
            "cv_folds": self.cv_folds, "tune_iterations": self.tune_iterations,
        }


@dataclass
class TrainingRunResult:
    model_name: str
    success: bool
    metrics: Optional[ClassificationMetrics] = None
    training_duration: Optional[float] = None
    model_path: Optional[str] = None
    version: Optional[int] = None
    error: Optional[str] = None
    # Extras populated in thorough mode (None otherwise)
    threshold: float = DEFAULT_THRESHOLD
    cross_validation: Optional[dict] = None
    best_params: Optional[dict] = None
    calibration: Optional[dict] = None
    metrics_at_default_threshold: Optional[ClassificationMetrics] = None
    serves_live: bool = True


def file_sha256(path) -> str:
    """SHA-256 of a file, streamed (model bundles can be tens of MB)."""
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def _class_weight_for(prepared: PreparedData) -> Optional[str]:
    """Avoid double-correcting for imbalance: only use class_weight='balanced'
    when SMOTE was NOT already applied to the training data (Section 16)."""
    return "balanced" if prepared.imbalance_method == "class_weight" else None


def _positive_proba(model, X) -> np.ndarray:
    return model.predict_proba(X)[:, 1]


def train_single_model(
    model_key: str,
    prepared: PreparedData,
    dataset_name: str,
    db_path=None,
    options: Optional[TrainingOptions] = None,
) -> TrainingRunResult:
    if model_key not in MODEL_FACTORIES:
        return TrainingRunResult(
            model_name=model_key, success=False,
            error=f"Unknown model '{model_key}'. Must be one of {list(MODEL_FACTORIES)}.",
        )

    options = options or TrainingOptions()
    build_fn = MODEL_FACTORIES[model_key]
    class_weight = _class_weight_for(prepared)
    serves_live = prepared.schema == LIVE_SCHEMA

    try:
        start = time.perf_counter()

        # ---- 1. optional hyperparameter search (training split only) ------
        best_params: dict = {}
        tuned_score: Optional[float] = None
        if options.tune:
            best_params, tuned_score = tune_hyperparameters(
                prepared, model_key, n_iter=options.tune_iterations, random_state=42
            )

        # ---- 2. final fit on the (possibly SMOTE-resampled) training split -
        model = build_fn(class_weight=class_weight, random_state=42, y_train=prepared.y_train, **best_params)
        model.fit(prepared.X_train, prepared.y_train)

        # ---- 3. optional cross-validation (mean +/- std, fold-safe) -------
        cv_result = None
        if options.cross_validate:
            cv_result = cross_validate_model(
                prepared, model_key, best_params, n_splits=options.cv_folds, random_state=42
            )

        # ---- 4. out-of-fold scores -> calibrator and/or decision threshold -
        oof = None
        if options.calibrate or options.optimise_threshold:
            oof = out_of_fold_probabilities(
                prepared, model_key, best_params, n_splits=options.cv_folds, random_state=42
            )

        calibration_info: Optional[dict] = None
        served_model = model
        oof_for_threshold = oof
        if options.calibrate:
            if oof is None:
                logger.warning("Calibration skipped for %s: too few fraud cases to cross-validate.", model_key)
            else:
                y_orig = prepared.y_train_original
                method = choose_calibration_method(int(np.sum(y_orig)))
                calibrator = ScoreCalibrator(method).fit(oof, y_orig)
                served_model = CalibratedModel(model, calibrator)
                oof_for_threshold = calibrator.predict(oof)
                calibration_info = {"method": method, "fitted_on": "out-of-fold training predictions"}

        threshold_choice = ThresholdChoice(DEFAULT_THRESHOLD, "default", float("nan"), float("nan"), float("nan"))
        if options.optimise_threshold:
            if oof_for_threshold is None:
                logger.warning("Threshold tuning skipped for %s: too few fraud cases.", model_key)
            else:
                threshold_choice = select_threshold(
                    prepared.y_train_original, oof_for_threshold, strategy=options.threshold_strategy
                )
        threshold = threshold_choice.threshold

        duration = time.perf_counter() - start

        # ---- 5. evaluate ONCE on the untouched test set --------------------
        y_proba = _positive_proba(served_model, prepared.X_test)
        y_pred = (y_proba >= threshold).astype(int)
        metrics = compute_classification_metrics(prepared.y_test, y_pred, y_proba)
        metrics_default = compute_classification_metrics(
            prepared.y_test, (y_proba >= DEFAULT_THRESHOLD).astype(int), y_proba
        )
        if calibration_info is not None:
            raw_proba = _positive_proba(model, prepared.X_test)
            calibration_info["brier_before"] = float(
                compute_classification_metrics(prepared.y_test, (raw_proba >= 0.5).astype(int), raw_proba).brier_score
            )
            calibration_info["brier_after"] = float(metrics.brier_score)

        bundle = {
            "model": served_model,
            "preprocessor": prepared.preprocessor,
            "feature_names": prepared.feature_names,
            "schema": prepared.schema,
            "model_name": model_key,
            "threshold": float(threshold),
        }

        # Every training run gets its own permanent, never-overwritten
        # artifact file (doc item 6: model versioning / retraining history).
        version = crud.get_next_model_version(model_key, db_path=db_path)
        versioned_out_path = model_versioned_path(model_key, version)
        joblib.dump(bundle, versioned_out_path)
        checksum = file_sha256(versioned_out_path)

        meta = {
            "model_name": model_key,
            "display_name": DISPLAY_NAMES[model_key],
            "schema": prepared.schema,
            "serves_live_predictions": serves_live,
            "feature_names": prepared.feature_names,
            "num_features": len(prepared.feature_names),
            "imbalance_method": prepared.imbalance_method,
            "dataset_name": dataset_name,
            "training_duration_seconds": duration,
            "metrics": metrics.as_dict(),                       # at the operating threshold below
            "metrics_at_default_threshold": metrics_default.as_dict(),
            "threshold": float(threshold),
            "threshold_selection": threshold_choice.as_dict(),
            "options": options.as_dict(),
            "best_params": best_params or None,
            "tuning_cv_pr_auc": tuned_score,
            "cross_validation": cv_result.as_dict() if cv_result else None,
            "calibration": calibration_info,
            "curves": build_curve_bundle(prepared.y_test, y_proba),
            "version": version,
            "sha256": checksum,
        }
        model_versioned_meta_path(model_key, version).write_text(json.dumps(meta, indent=2))

        crud.record_training_run(
            model_name=model_key,
            dataset_name=dataset_name,
            accuracy=metrics.accuracy,
            precision_score=metrics.precision,
            recall=metrics.recall,
            f1_score=metrics.f1_score,
            roc_auc=metrics.roc_auc,
            pr_auc=metrics.pr_auc,
            training_duration=duration,
            model_path=str(versioned_out_path),
            db_path=db_path,
            schema_name=prepared.schema,
        )

        result_path = versioned_out_path
        if serves_live:
            # Only a live-schema model may become "the model being served":
            # copy (byte-identical, so the checksum stays valid) onto the fixed
            # path predictor.py always loads from and flip the DB is_active flag.
            out_path = model_path(model_key)
            shutil.copy2(versioned_out_path, out_path)
            model_meta_path(model_key).write_text(json.dumps(meta, indent=2))
            crud.activate_model_version(model_key, version, db_path=db_path)
            result_path = out_path
        else:
            logger.info(
                "Model %s v%d was trained on the '%s' schema (evaluation only): kept as a versioned "
                "artifact and NOT activated, so the live model is unchanged.",
                model_key, version, prepared.schema,
            )

        logger.info(
            "Trained %s v%d in %.2fs — threshold=%.3f accuracy=%.4f precision=%.4f recall=%.4f "
            "f1=%.4f roc_auc=%.4f pr_auc=%.4f",
            model_key, version, duration, threshold, metrics.accuracy, metrics.precision, metrics.recall,
            metrics.f1_score, metrics.roc_auc, metrics.pr_auc,
        )

        return TrainingRunResult(
            model_name=model_key, success=True, metrics=metrics,
            training_duration=duration, model_path=str(result_path), version=version,
            threshold=float(threshold),
            cross_validation=cv_result.as_dict() if cv_result else None,
            best_params=best_params or None,
            calibration=calibration_info,
            metrics_at_default_threshold=metrics_default,
            serves_live=serves_live,
        )

    except ImportError as exc:
        logger.warning("Skipped training %s: %s", model_key, exc)
        return TrainingRunResult(model_name=model_key, success=False, error=str(exc))
    except Exception as exc:  # noqa: BLE001 - surfaced to the Model Training screen, not swallowed
        logger.exception("Training failed for %s", model_key)
        return TrainingRunResult(model_name=model_key, success=False, error=str(exc))


def train_models(
    model_keys: list[str],
    prepared: PreparedData,
    dataset_name: str,
    db_path=None,
    options: Optional[TrainingOptions] = None,
) -> list[TrainingRunResult]:
    """Train several models against the SAME prepared split (Section 18's
    checklist UI) so results are directly comparable."""
    return [
        train_single_model(key, prepared, dataset_name, db_path=db_path, options=options)
        for key in model_keys
    ]


def _version_schema(model_name: str, version: int) -> Optional[str]:
    """Which dataset schema a stored version was trained on (from its meta
    JSON, falling back to the bundle itself)."""
    meta_file = model_versioned_meta_path(model_name, version)
    if meta_file.exists():
        try:
            return json.loads(meta_file.read_text()).get("schema")
        except (OSError, ValueError):
            pass
    bundle_file = model_versioned_path(model_name, version)
    if bundle_file.exists():
        try:
            return joblib.load(bundle_file).get("schema")
        except Exception:  # noqa: BLE001
            return None
    return None


def switch_active_version(model_name: str, version: int, db_path=None) -> bool:
    """Roll the currently-SERVED artifact for `model_name` back (or forward)
    to a specific previously-trained `version` (model versioning — doc item
    6), without retraining. Copies that version's permanent artifact onto
    the fixed path src.models.predictor always loads from, flips the DB's
    is_active flag to match, and clears the predictor's cache so the very
    next prediction uses it. Returns False (and changes nothing) if that
    version doesn't exist or was trained on an evaluation-only schema."""
    versioned_bundle = model_versioned_path(model_name, version)
    versioned_meta = model_versioned_meta_path(model_name, version)
    if not versioned_bundle.exists():
        return False

    schema = _version_schema(model_name, version)
    if schema is not None and schema != LIVE_SCHEMA:
        logger.warning(
            "Refused to activate %s v%d: it was trained on the '%s' schema and cannot serve live predictions.",
            model_name, version, schema,
        )
        return False

    shutil.copy2(versioned_bundle, model_path(model_name))
    if versioned_meta.exists():
        shutil.copy2(versioned_meta, model_meta_path(model_name))

    activated = crud.activate_model_version(model_name, version, db_path=db_path)
    if activated is None:
        return False

    from src.models.predictor import clear_model_cache
    clear_model_cache()
    logger.info("Switched active version of '%s' to v%d.", model_name, version)
    return True
