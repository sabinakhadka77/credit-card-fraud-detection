"""
src/evaluation/saved_runs.py

Reads back the training runs the Model Training screen saved, for the Model
Evaluation screen — grouped BY DATASET so results from different datasets are
never mixed in one comparison (a Random Forest scored on the demo data and one
scored on the 40,000-row file are different experiments).

Source of truth: the `model_training_runs` table says WHICH runs exist (latest
per model+dataset); each run's full detail (threshold, cross-validation,
calibration, ROC/PR curves) lives in its versioned `<model>_v<N>_meta.json`.
Nothing here is computed or invented — a run whose meta file is missing is
skipped and logged, not faked.

Legacy fallback: databases/models created before per-dataset tracking have only
the `<model>_meta.json` of the active model; those are still shown.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from typing import Optional

from config.settings import IMPLEMENTED_MODELS, model_meta_path, model_versioned_meta_path
from src.database import crud
from src.evaluation.metrics import ClassificationMetrics
from src.utils.logging_setup import get_logger

logger = get_logger()


@dataclass
class SavedRun:
    model_name: str
    dataset_name: str
    version: Optional[int]
    schema: Optional[str]
    serves_live: bool
    metrics: ClassificationMetrics
    meta: dict

    @property
    def curves(self) -> dict:
        return self.meta.get("curves") or {}

    @property
    def n_test_fraud(self) -> Optional[int]:
        return self.curves.get("n_test_fraud")


def _metrics_from_meta(meta: dict) -> ClassificationMetrics:
    # Keep only fields this dataclass knows, so a meta written by a newer or
    # older version still loads instead of raising TypeError.
    known = ClassificationMetrics.__dataclass_fields__.keys()
    return ClassificationMetrics(**{k: v for k, v in meta["metrics"].items() if k in known})


def _run_from_meta(model_name: str, dataset_name: str, version, meta: dict) -> SavedRun:
    schema = meta.get("schema")
    return SavedRun(
        model_name=model_name,
        dataset_name=dataset_name,
        version=version,
        schema=schema,
        serves_live=bool(meta.get("serves_live_predictions", schema in (None, "bank_transactions"))),
        metrics=_metrics_from_meta(meta),
        meta=meta,
    )


def load_saved_runs(db_path=None) -> dict[str, dict[str, SavedRun]]:
    """{dataset_name: {model_name: SavedRun}} — latest run per (model, dataset)."""
    grouped: dict[str, dict[str, SavedRun]] = {}

    try:
        rows = crud.list_latest_runs_per_dataset(db_path=db_path)
    except Exception:  # noqa: BLE001 - an unreadable DB must not break the screen
        logger.exception("Could not read model_training_runs; falling back to model meta files.")
        rows = []

    for row in rows:
        model_name, version = row["model_name"], row["version"]
        if model_name not in IMPLEMENTED_MODELS:
            continue
        meta_file = model_versioned_meta_path(model_name, version)
        if not meta_file.exists():
            logger.warning("Model Evaluation: meta file for %s v%s is missing (%s); skipped.", model_name, version, meta_file)
            continue
        try:
            meta = json.loads(meta_file.read_text())
            grouped.setdefault(row["dataset_name"], {})[model_name] = _run_from_meta(
                model_name, row["dataset_name"], version, meta
            )
        except (OSError, ValueError, KeyError, TypeError):
            logger.exception("Model Evaluation: could not read %s; skipped.", meta_file)

    if grouped:
        return grouped

    # Legacy fallback: only the active models' meta files exist.
    for model_name in IMPLEMENTED_MODELS:
        meta_file = model_meta_path(model_name)
        if not meta_file.exists():
            continue
        try:
            meta = json.loads(meta_file.read_text())
            dataset = meta.get("dataset_name", "unknown dataset")
            grouped.setdefault(dataset, {})[model_name] = _run_from_meta(model_name, dataset, meta.get("version"), meta)
        except (OSError, ValueError, KeyError, TypeError):
            logger.exception("Model Evaluation: could not read %s; skipped.", meta_file)
    return grouped
