"""
src/evaluation/external_validation.py

External validation: score an ALREADY-TRAINED model on a dataset it has never
seen, and report how well it generalises.

Why this exists
---------------
The Model Training screen evaluates each model on a 20% test split carved out of
the SAME file it trained on. That answers "does it work on held-out rows of this
dataset?", not "does it work on a different dataset?". External validation is
the second question: the model, its fitted preprocessor and its decision
threshold are loaded exactly as they were saved, and nothing is re-fitted,
re-tuned or re-thresholded on the new data.

Guarantees (each one is tested in tests/test_external_validation.py)
-------------------------------------------------------------------
* No leakage: the stored preprocessor is only `.transform()`-ed, never fitted.
* The model's own tuned threshold is used (the 0.5 result is reported too).
* A dataset in a different schema is REFUSED with a clear message rather than
  silently mis-scored (models are schema-isolated — see README "ML Pipeline").
* Rows that cannot be scored (missing feature values) are dropped AND counted,
  never hidden. Categories the model never saw during training are counted too,
  because they are direct evidence of dataset shift.
* Every number comes from real predictions; nothing is fabricated.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd

from config.settings import IMPLEMENTED_MODELS
from src.evaluation.metrics import (
    ClassificationMetrics,
    build_curve_bundle,
    compute_classification_metrics,
)
from src.models.predictor import (
    FeatureMismatchError,
    LoadedModel,
    load_versioned_model,
)
from src.preprocessing.pipeline import (
    SchemaDetectionError,
    clean_dataset,
    detect_dataset_schema,
    engineer_for_schema,
    load_dataset,
    raw_feature_columns_for_schema,
    target_column,
)
from src.utils.logging_setup import get_logger

logger = get_logger()

DEFAULT_THRESHOLD = 0.5


class ExternalSchemaMismatchError(ValueError):
    """The external dataset's schema differs from the schema the model was trained on."""


class ExternalDatasetError(ValueError):
    """The external dataset cannot be evaluated (bad labels, no usable rows, ...)."""


@dataclass
class ExternalValidationResult:
    model_name: str
    version: Optional[int]
    schema: str
    trained_on: Optional[str]          # dataset the model was trained on (None if unknown)
    tested_on: str                     # external dataset file name
    threshold: float
    rows_in_file: int
    rows_evaluated: int
    fraud_count: int
    fraud_rate_pct: float
    duplicates_dropped: int
    rows_dropped_missing_values: int
    unseen_categories: dict            # {feature: [category values the model never saw]}
    metrics: ClassificationMetrics                         # at the model's own threshold
    metrics_at_default_threshold: ClassificationMetrics    # at 0.5, for reference
    training_metrics: Optional[dict] = None                # the model's own held-out-split metrics
    curves: dict = field(default_factory=dict)
    seconds: float = 0.0

    @property
    def single_class(self) -> bool:
        return self.fraud_count in (0, self.rows_evaluated)

    def generalisation_gap(self) -> dict:
        """external - training for the headline metrics (negative = got worse).
        Empty if the model has no stored training metrics (older artifact)."""
        if not self.training_metrics:
            return {}
        out = {}
        for key in ("accuracy", "precision", "recall", "f1_score", "roc_auc", "pr_auc"):
            before, after = self.training_metrics.get(key), getattr(self.metrics, key)
            if before is not None and not (np.isnan(before) or np.isnan(after)):
                out[key] = float(after) - float(before)
        return out

    def as_dict(self) -> dict:
        return {
            "model_name": self.model_name, "version": self.version, "schema": self.schema,
            "trained_on": self.trained_on, "tested_on": self.tested_on,
            "threshold": self.threshold,
            "rows_in_file": self.rows_in_file, "rows_evaluated": self.rows_evaluated,
            "fraud_count": self.fraud_count, "fraud_rate_pct": self.fraud_rate_pct,
            "duplicates_dropped": self.duplicates_dropped,
            "rows_dropped_missing_values": self.rows_dropped_missing_values,
            "unseen_categories": self.unseen_categories,
            "metrics": self.metrics.as_dict(),
            "metrics_at_default_threshold": self.metrics_at_default_threshold.as_dict(),
            "training_metrics": self.training_metrics,
            "generalisation_gap": self.generalisation_gap(),
            "curves": self.curves,
            "seconds": self.seconds,
        }


def _unseen_categories(preprocessor, features: pd.DataFrame) -> dict:
    """Categories present in the new data but absent from what the fitted
    OneHotEncoder saw in training. The encoder ignores them (all-zero row), so
    scoring still works — but the model is then guessing on that feature."""
    unseen: dict = {}
    try:
        for name, transformer, columns in preprocessor.transformers_:
            categories = getattr(transformer, "categories_", None)
            if categories is None:
                continue
            for column, known in zip(columns, categories):
                new = sorted({str(v) for v in features[column].unique()} - {str(k) for k in known})
                if new:
                    unseen[column] = new
    except Exception:  # noqa: BLE001 - diagnostic only; must never block the evaluation
        logger.exception("Could not compute unseen categories; continuing without them.")
    return unseen


def evaluate_loaded_model(
    loaded: LoadedModel,
    df: pd.DataFrame,
    tested_on: str,
    version: Optional[int] = None,
    trained_on: Optional[str] = None,
    training_metrics: Optional[dict] = None,
) -> ExternalValidationResult:
    """Score `df` with an already-loaded model bundle. Pure: nothing is fitted."""
    start = time.perf_counter()

    try:
        schema = detect_dataset_schema(df)
    except SchemaDetectionError as exc:
        raise ExternalSchemaMismatchError(
            f"'{tested_on}' does not match any supported dataset layout, so it cannot be used to "
            f"test this model (trained on the '{loaded.schema}' schema). {exc}"
        ) from exc
    if schema != loaded.schema:
        raise ExternalSchemaMismatchError(
            f"'{tested_on}' is a '{schema}' dataset but this model was trained on the "
            f"'{loaded.schema}' schema. Models only understand the columns they were trained on, so "
            f"test it on another '{loaded.schema}' file (or train a model on '{schema}' data first)."
        )

    rows_in_file = len(df)
    cleaned, report = clean_dataset(df, schema)
    target = target_column(schema)

    labels = pd.to_numeric(cleaned[target], errors="coerce")
    if labels.isna().any() or not set(labels.unique()).issubset({0, 1}):
        raise ExternalDatasetError(
            f"The label column '{target}' in '{tested_on}' must contain only 0 (legitimate) and "
            "1 (fraud). Fix the file and try again."
        )
    cleaned = cleaned.assign(**{target: labels.astype(int)})

    try:
        engineered = engineer_for_schema(cleaned, schema)
    except (ValueError, KeyError) as exc:
        raise ExternalDatasetError(f"'{tested_on}' is missing columns the model needs: {exc}") from exc

    raw_cols = raw_feature_columns_for_schema(schema)
    features = engineered[raw_cols]
    usable = ~features.isna().any(axis=1)
    dropped_missing = int((~usable).sum())
    features, y = features[usable], engineered.loc[usable, target].to_numpy()
    if len(features) == 0:
        raise ExternalDatasetError(f"No usable rows in '{tested_on}' after removing rows with missing feature values.")

    unseen = _unseen_categories(loaded.preprocessor, features)

    # transform() ONLY — the preprocessor was fitted on the training split and must not change.
    X = loaded.preprocessor.transform(features)
    if X.shape[1] != len(loaded.feature_names):
        raise FeatureMismatchError(
            f"Feature mismatch for '{loaded.model_name}': the dataset produced {X.shape[1]} columns "
            f"but the model was trained on {len(loaded.feature_names)}. Retrain the model."
        )

    proba = loaded.model.predict_proba(X)[:, 1]
    metrics = compute_classification_metrics(y, (proba >= loaded.threshold).astype(int), proba)
    metrics_default = compute_classification_metrics(y, (proba >= DEFAULT_THRESHOLD).astype(int), proba)

    fraud = int(y.sum())
    return ExternalValidationResult(
        model_name=loaded.model_name, version=version, schema=schema,
        trained_on=trained_on, tested_on=tested_on, threshold=float(loaded.threshold),
        rows_in_file=rows_in_file, rows_evaluated=int(len(y)), fraud_count=fraud,
        fraud_rate_pct=round(100 * fraud / len(y), 3),
        duplicates_dropped=report.duplicate_rows_dropped,
        rows_dropped_missing_values=dropped_missing,
        unseen_categories=unseen,
        metrics=metrics, metrics_at_default_threshold=metrics_default,
        training_metrics=training_metrics,
        curves=build_curve_bundle(y, proba),
        seconds=time.perf_counter() - start,
    )


def evaluate_saved_model(
    model_key: str,
    version: int,
    dataset_path: Path | str,
    trained_on: Optional[str] = None,
    training_metrics: Optional[dict] = None,
) -> ExternalValidationResult:
    """Load one stored model version (SHA-256 verified) and score an external file."""
    dataset_path = Path(dataset_path)
    loaded = load_versioned_model(model_key, version)
    df = load_dataset(dataset_path)
    return evaluate_loaded_model(
        loaded, df, tested_on=dataset_path.name, version=version,
        trained_on=trained_on, training_metrics=training_metrics,
    )


def evaluate_saved_runs(runs: dict, dataset_path: Path | str) -> list[ExternalValidationResult]:
    """Evaluate every model in `runs` ({model_name: SavedRun}, i.e. one entry of
    src.evaluation.saved_runs.load_saved_runs()) on one external file. A model that
    fails (e.g. artifact missing) is skipped and logged; schema mismatches are re-raised
    because they apply to the whole set."""
    results = []
    for model_name, run in runs.items():
        try:
            results.append(evaluate_saved_model(
                model_name, run.version, dataset_path,
                trained_on=run.dataset_name, training_metrics=run.metrics.as_dict(),
            ))
        except ExternalSchemaMismatchError:
            raise
        except Exception:  # noqa: BLE001 - one broken artifact must not hide the others
            logger.exception("External validation skipped %s v%s.", model_name, run.version)
    return results


def results_to_markdown(results: list, mode: str) -> str:
    """Markdown report for one external file scored by several models (shared by the
    CLI script and the Model Evaluation screen)."""

    r0 = results[0]
    lines = [
        f"### External validation — trained on `{r0.trained_on}`, tested on `{r0.tested_on}`",
        "",
        f"Test file: {r0.rows_evaluated:,} rows evaluated ({r0.rows_in_file:,} in file), "
        f"{r0.fraud_count} fraud ({r0.fraud_rate_pct}%). Mode: {mode}. "
        f"Generated {datetime.now():%Y-%m-%d %H:%M}.",
        "",
        "Each model is scored with its OWN stored preprocessor and decision threshold; nothing is "
        "re-fitted or re-tuned on the test file.",
        "",
        "| Model | Threshold | Accuracy | Precision | Recall | F1 | ROC-AUC | PR-AUC |",
        "|---|---|---|---|---|---|---|---|",
    ]
    for r in results:
        m = r.metrics
        lines.append(
            f"| {IMPLEMENTED_MODELS.get(r.model_name, r.model_name)} | {r.threshold:.3f} | {m.accuracy:.4f} | "
            f"{m.precision:.3f} | {m.recall:.3f} | {m.f1_score:.3f} | {m.roc_auc:.3f} | {m.pr_auc:.3f} |"
        )

    lines += ["", "**Generalisation: held-out split of the training file vs this external file**", "",
              "| Model | F1 (train split → external) | ROC-AUC (train split → external) | PR-AUC (train split → external) |",
              "|---|---|---|---|"]
    for r in results:
        t, m = r.training_metrics, r.metrics
        if t:
            lines.append(
                f"| {IMPLEMENTED_MODELS.get(r.model_name, r.model_name)} | {t['f1_score']:.3f} → {m.f1_score:.3f} | "
                f"{t['roc_auc']:.3f} → {m.roc_auc:.3f} | {t['pr_auc']:.3f} → {m.pr_auc:.3f} |"
            )

    lines += ["", "**Confusion counts on the external file**", "", "| Model | TP | FP | FN | TN |", "|---|---|---|---|---|"]
    for r in results:
        m = r.metrics
        lines.append(f"| {IMPLEMENTED_MODELS.get(r.model_name, r.model_name)} | {m.true_positives} | "
                     f"{m.false_positives} | {m.false_negatives} | {m.true_negatives} |")

    notes = []
    if r0.rows_dropped_missing_values:
        notes.append(f"{r0.rows_dropped_missing_values} row(s) were dropped for missing feature values.")
    if r0.duplicates_dropped:
        notes.append(f"{r0.duplicates_dropped} exact duplicate row(s) were dropped.")
    if r0.unseen_categories:
        notes.append("Categories never seen in training (ignored by the encoder): "
                     + "; ".join(f"{k}: {', '.join(v)}" for k, v in r0.unseen_categories.items()) + ".")
    notes.append(results[0].metrics.accuracy_caveat())
    lines += ["", *[f"- {n}" for n in notes], ""]
    return "\n".join(lines)
