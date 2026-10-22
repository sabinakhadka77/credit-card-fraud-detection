"""
src/models/predictor.py

Section 17A / 41 / 36: the model, its fitted preprocessor, and its
feature_names are ALWAYS loaded and used together as one bundle — never a
bare model.pkl with hoped-for column alignment. If an incoming transaction's
engineered feature columns don't match what the model was trained on, this
raises a clear, user-readable error instead of silently mis-predicting.

This is the ONE place inference happens (Section 15/20A) — the Live
Monitor, the Offline Simulator, and the manual "New Transaction" form all
call `predict_transaction()` through the fraud detection engine (Phase 7),
never duplicating this logic per screen.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

import joblib
import pandas as pd

from config.settings import model_path
from src.preprocessing.feature_engineering import (
    bank_feature_columns,
    engineer_bank_transaction_features,
)
from src.utils.logging_setup import get_logger

logger = get_logger()


class ModelNotFoundError(FileNotFoundError):
    """Raised when a requested model's .pkl bundle doesn't exist on disk
    (Section 36 — 'missing model')."""


class FeatureMismatchError(ValueError):
    """Raised when an incoming transaction's engineered features don't
    align with what the loaded model expects (Section 17A/36/41)."""


class UnsupportedModelSchemaError(ValueError):
    """Raised if something tries to use a creditcard-schema model for live
    inference — only bank_transactions-schema models may serve live
    predictions (Section 41)."""


class ModelIntegrityError(RuntimeError):
    """Raised when a model file's SHA-256 no longer matches the checksum
    recorded when it was trained — the file was corrupted, truncated, or
    replaced. The model is NOT loaded (joblib/pickle files can execute code
    when loaded, so an unexpected file must never be opened)."""


@dataclass
class LoadedModel:
    model_name: str
    model: object
    preprocessor: object
    feature_names: list[str]
    schema: str
    # Decision cut-off chosen at training time (default 0.5 for bundles saved
    # by older versions / fast-mode training).
    threshold: float = 0.5


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def _verify_integrity(path: Path, model_key: str) -> None:
    """Compare the bundle's SHA-256 with the one in its `<key>_meta.json`.

    Scope, honestly: this catches accidental corruption and a model file
    swapped for a different one. It is NOT a signature — someone who can
    rewrite both the .pkl and the meta JSON can update both. Legacy models
    trained before checksums existed are loaded with a warning.
    """
    meta_path = path.with_name(path.stem + "_meta.json")
    if not meta_path.exists():
        return
    try:
        expected = json.loads(meta_path.read_text()).get("sha256")
    except (OSError, ValueError):
        logger.warning("Model meta for '%s' is unreadable; skipping integrity check.", model_key)
        return
    if not expected:
        logger.warning("Model '%s' has no recorded checksum (trained by an older version); loading unverified.", model_key)
        return
    actual = _sha256(path)
    if actual != expected:
        raise ModelIntegrityError(
            f"The model file for '{model_key}' failed its integrity check (expected SHA-256 "
            f"{expected[:12]}…, found {actual[:12]}…). It may be corrupted or have been replaced. "
            "Retrain the model from the Model Training screen."
        )


def _load_bundle_uncached(model_key: str) -> dict:
    path = model_path(model_key)
    if not path.exists():
        raise ModelNotFoundError(
            f"No trained model found for '{model_key}' at {path}. "
            "Train it first from the Model Training screen (or "
            "src.models.trainer.train_single_model)."
        )
    _verify_integrity(path, model_key)
    return joblib.load(path)


@lru_cache(maxsize=8)
def _load_bundle_cached(model_key: str, mtime: float) -> dict:
    # `mtime` is part of the cache key so a re-trained model (newer file)
    # is picked up automatically instead of serving a stale cached bundle.
    return _load_bundle_uncached(model_key)


def load_model(model_key: str, use_cache: bool = True) -> LoadedModel:
    """Load a model's full bundle (model + preprocessor + feature_names +
    schema) as one unit — the core requirement of Section 17A."""
    path = model_path(model_key)
    if use_cache and path.exists():
        bundle = _load_bundle_cached(model_key, path.stat().st_mtime)
    else:
        bundle = _load_bundle_uncached(model_key)

    return LoadedModel(
        model_name=bundle["model_name"],
        model=bundle["model"],
        preprocessor=bundle["preprocessor"],
        feature_names=bundle["feature_names"],
        schema=bundle["schema"],
        threshold=float(bundle.get("threshold", 0.5)),
    )


def load_versioned_model(model_key: str, version: int) -> LoadedModel:
    """Load ONE specific stored version of a model — used by the Model Evaluation
    screen to inspect models trained on evaluation-only datasets, which are never
    copied onto the live 'active' path. Same SHA-256 integrity check as live
    loading; never cached (evaluation is occasional, and a version is immutable)."""
    from config.settings import model_versioned_path

    path = model_versioned_path(model_key, version)
    if not path.exists():
        raise ModelNotFoundError(f"No stored artifact for '{model_key}' v{version} at {path}.")
    _verify_integrity(path, f"{model_key} v{version}")
    bundle = joblib.load(path)
    return LoadedModel(
        model_name=bundle["model_name"],
        model=bundle["model"],
        preprocessor=bundle["preprocessor"],
        feature_names=bundle["feature_names"],
        schema=bundle["schema"],
        threshold=float(bundle.get("threshold", 0.5)),
    )


def _validate_feature_alignment(transformed_width: int, expected: list[str], model_key: str) -> None:
    if transformed_width != len(expected):
        raise FeatureMismatchError(
            f"Feature mismatch for model '{model_key}': the incoming transaction produced "
            f"{transformed_width} feature column(s) after preprocessing, but this model was "
            f"trained on {len(expected)}. This usually means the model was trained on a "
            "different schema version than the one currently generating transactions — "
            "retrain the model rather than trusting this prediction."
        )


def predict_transaction(model_key: str, transaction: dict | pd.DataFrame) -> dict:
    """Predict fraud probability for ONE transaction using the given model.

    `transaction` must supply the raw bank-transaction fields: amount,
    transaction_time, merchant_category, location, device, transaction_type
    — exactly what a manual entry, a simulator tick, or a CSV row all
    naturally have (Section 15).

    Returns: {"prediction": 0|1, "fraud_probability": float, "model_name": str,
              "threshold": float}   (prediction = probability >= the model's
              stored decision threshold, 0.5 unless training tuned it)
    """
    loaded = load_model(model_key)

    if loaded.schema != "bank_transactions":
        raise UnsupportedModelSchemaError(
            f"Model '{model_key}' was trained on the '{loaded.schema}' schema and cannot be "
            "used for live transaction inference — only models trained on the "
            "'bank_transactions' schema may serve live predictions (Section 41)."
        )

    if isinstance(transaction, dict):
        transaction = pd.DataFrame([transaction])

    engineered = engineer_bank_transaction_features(transaction)
    raw_cols = bank_feature_columns()
    X = loaded.preprocessor.transform(engineered[raw_cols])

    _validate_feature_alignment(X.shape[1], loaded.feature_names, model_key)

    proba = float(loaded.model.predict_proba(X)[0, 1])
    prediction = int(proba >= loaded.threshold)

    return {
        "prediction": prediction,
        "fraud_probability": proba,
        "model_name": model_key,
        "threshold": loaded.threshold,
    }


def clear_model_cache() -> None:
    """Force the next load_model() call to re-read from disk — used after
    (re)training a model so Settings/Live Monitor pick up the new bundle
    immediately rather than waiting for the mtime-based cache to notice."""
    _load_bundle_cached.cache_clear()
