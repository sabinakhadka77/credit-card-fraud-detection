"""
src/preprocessing/pipeline.py

Orchestrates the full data-mining pipeline (Section 16/43):
  load -> validate -> clean (missing/duplicates) -> EDA summary ->
  train/test split -> fit preprocessor on TRAIN ONLY -> imbalance handling
  (SMOTE or class-weighting) applied to TRAIN ONLY -> ready-to-train arrays.

Avoids data leakage by construction: split happens before anything is
fit, and SMOTE/scaling statistics are learned from X_train alone
(Section 16):

    Dataset -> Train/Test Split -> SMOTE only on training data ->
    Model Training -> Untouched Test Set -> Evaluation
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Literal, Optional

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.model_selection import train_test_split

from src.preprocessing.feature_engineering import (
    bank_feature_columns,
    creditcard_feature_columns,
    engineer_bank_transaction_features,
    engineer_creditcard_features,
    engineer_engineered_transaction_features,
    engineered_feature_columns,
)
from src.preprocessing.scaling import (
    build_bank_transaction_preprocessor,
    build_creditcard_preprocessor,
    build_engineered_transaction_preprocessor,
    get_output_feature_names,
)
from src.utils.logging_setup import get_logger

logger = get_logger()

SchemaName = Literal["bank_transactions", "creditcard", "engineered_transactions"]


class SchemaDetectionError(ValueError):
    """Raised when a dataset matches neither supported schema."""


class MissingDatasetError(FileNotFoundError):
    """Raised when a required dataset file does not exist (Section 36)."""


# ---------------------------------------------------------------------------
# Loading & schema detection
# ---------------------------------------------------------------------------

def load_dataset(path: Path | str) -> pd.DataFrame:
    path = Path(path)
    if not path.exists():
        raise MissingDatasetError(
            f"Dataset not found at {path}. If this is the public creditcard.csv dataset, "
            "download it and place it at data/raw/creditcard.csv (see README > Dataset Setup). "
            "If this is the demo dataset, run scripts/generate_demo_data.py first."
        )
    return pd.read_csv(path)


def detect_dataset_schema(df: pd.DataFrame) -> SchemaName:
    """Identify which of the three supported schemas a loaded DataFrame matches."""
    columns = set(df.columns)
    if {"Time", "Amount", "Class"}.issubset(columns) and any(c.startswith("V") for c in columns):
        return "creditcard"
    if {"amount", "transaction_time", "merchant_category", "location", "device",
        "transaction_type", "is_fraud"}.issubset(columns):
        return "bank_transactions"
    if {"Amount", "Hour", "Merchant_Category", "Transaction_Type", "Country_Type",
        "Is_Fraud"}.issubset(columns):
        return "engineered_transactions"
    raise SchemaDetectionError(
        "Dataset columns do not match any supported schema "
        "(creditcard: Time/V1../Amount/Class; bank_transactions: "
        "amount/transaction_time/merchant_category/location/device/transaction_type/is_fraud; "
        "or engineered_transactions: Amount/Hour/Merchant_Category/Transaction_Type/"
        "Country_Type/Is_Fraud)."
    )


def target_column(schema: SchemaName) -> str:
    if schema == "creditcard":
        return "Class"
    if schema == "engineered_transactions":
        return "Is_Fraud"
    return "is_fraud"


# ---------------------------------------------------------------------------
# Cleaning (Section 16 steps 1-6)
# ---------------------------------------------------------------------------

@dataclass
class CleaningReport:
    original_rows: int
    duplicate_rows_dropped: int
    missing_value_counts: dict
    rows_dropped_for_missing_target: int
    final_rows: int


def clean_dataset(df: pd.DataFrame, schema: SchemaName) -> tuple[pd.DataFrame, CleaningReport]:
    """Drop exact duplicate rows and rows with a missing target label.
    Reports (does not silently hide) missing-value counts per column so the
    caller/UI can decide on imputation strategy."""
    original_rows = len(df)
    target = target_column(schema)

    missing_counts = df.isna().sum()
    missing_counts = {k: int(v) for k, v in missing_counts.items() if v > 0}

    deduped = df.drop_duplicates()
    duplicate_rows_dropped = original_rows - len(deduped)

    before_target_drop = len(deduped)
    deduped = deduped.dropna(subset=[target])
    rows_dropped_for_missing_target = before_target_drop - len(deduped)

    report = CleaningReport(
        original_rows=original_rows,
        duplicate_rows_dropped=duplicate_rows_dropped,
        missing_value_counts=missing_counts,
        rows_dropped_for_missing_target=rows_dropped_for_missing_target,
        final_rows=len(deduped),
    )
    logger.info(
        "Cleaned dataset: %s -> %s rows (dropped %s duplicates, %s missing-target rows).",
        original_rows, report.final_rows, duplicate_rows_dropped, rows_dropped_for_missing_target,
    )
    return deduped.reset_index(drop=True), report


# ---------------------------------------------------------------------------
# EDA (Section 43)
# ---------------------------------------------------------------------------

def generate_eda_summary(df: pd.DataFrame, schema: SchemaName) -> dict:
    """Descriptive statistics used by the Model Training screen / report —
    real, dynamically computed numbers only (Section 42)."""
    target = target_column(schema)
    amount_col = "Amount" if schema in ("creditcard", "engineered_transactions") else "amount"

    class_counts = df[target].value_counts().to_dict()
    total = len(df)
    fraud_count = int(class_counts.get(1, 0))

    return {
        "total_records": total,
        "fraud_count": fraud_count,
        "legitimate_count": total - fraud_count,
        "fraud_rate_pct": round(100 * fraud_count / total, 4) if total else 0.0,
        "amount_stats": df[amount_col].describe().to_dict(),
        "missing_value_counts": {k: int(v) for k, v in df.isna().sum().items() if v > 0},
    }


# ---------------------------------------------------------------------------
# Split + preprocess + imbalance handling
# ---------------------------------------------------------------------------

@dataclass
class PreparedData:
    X_train: np.ndarray
    X_test: np.ndarray
    y_train: np.ndarray
    y_test: np.ndarray
    preprocessor: ColumnTransformer
    feature_names: list[str]
    schema: SchemaName
    imbalance_method: str
    # The training split BEFORE SMOTE and BEFORE the preprocessor — i.e. the
    # real class distribution as raw engineered feature columns. Needed for
    # honest cross-validation (the scaler/encoder/SMOTE are re-fitted inside
    # every fold), out-of-fold threshold selection and probability
    # calibration. Optional so older code that builds PreparedData by hand
    # keeps working (those steps are then simply skipped).
    X_train_features: Optional[pd.DataFrame] = None
    y_train_original: Optional[np.ndarray] = None


def _engineer(df: pd.DataFrame, schema: SchemaName) -> pd.DataFrame:
    if schema == "bank_transactions":
        return engineer_bank_transaction_features(df)
    if schema == "engineered_transactions":
        return engineer_engineered_transaction_features(df)
    return engineer_creditcard_features(df)


def _raw_feature_columns(schema: SchemaName) -> list[str]:
    if schema == "bank_transactions":
        return bank_feature_columns()
    if schema == "engineered_transactions":
        return engineered_feature_columns()
    return creditcard_feature_columns()


def _build_preprocessor(schema: SchemaName) -> ColumnTransformer:
    if schema == "bank_transactions":
        return build_bank_transaction_preprocessor()
    if schema == "engineered_transactions":
        return build_engineered_transaction_preprocessor()
    return build_creditcard_preprocessor()


def train_test_split_stratified(
    df: pd.DataFrame, schema: SchemaName, test_size: float = 0.2, random_state: int = 42
) -> tuple[pd.DataFrame, pd.DataFrame, pd.Series, pd.Series]:
    target = target_column(schema)
    y = df[target].astype(int)
    X = df.drop(columns=[target])

    counts = y.value_counts()
    fraud_rows = int(counts.get(1, 0))
    if fraud_rows < 2 or int(counts.get(0, 0)) < 2:
        raise ValueError(
            f"The dataset has {fraud_rows} fraud and {int(counts.get(0, 0))} legitimate row(s). "
            "A stratified train/test split needs at least 2 fraud and 2 legitimate rows "
            "(and a useful evaluation needs many more) — check the dataset or its label column."
        )
    return train_test_split(X, y, test_size=test_size, random_state=random_state, stratify=y)


def apply_imbalance_handling(
    X_train: np.ndarray,
    y_train: np.ndarray,
    method: Literal["smote", "class_weight", "none"] = "smote",
    random_state: int = 42,
) -> tuple[np.ndarray, np.ndarray]:
    """Applied to the TRAINING split only — never the test set (Section 16).

    method="class_weight" performs no resampling here; the caller is
    expected to pass class_weight='balanced' to the estimator instead. This
    function still returns X_train/y_train unchanged in that case so the
    caller has one consistent call site regardless of method.
    """
    if method == "none" or method == "class_weight":
        return X_train, y_train

    if method == "smote":
        try:
            from imblearn.over_sampling import SMOTE
        except ImportError as exc:
            raise ImportError(
                "imbalanced-learn is not installed (see requirements.txt: "
                "imbalanced-learn>=0.12,<0.15). Install it, or choose Imbalance "
                "Handling = 'class_weight' in the Model Training screen instead."
            ) from exc

        smote = SMOTE(random_state=random_state)
        X_res, y_res = smote.fit_resample(X_train, y_train)
        logger.info(
            "SMOTE applied to training data only: %s -> %s rows.", len(y_train), len(y_res)
        )
        return X_res, y_res

    raise ValueError(f"Unknown imbalance handling method: {method}")


def prepare_dataset(
    df: pd.DataFrame,
    schema: Optional[SchemaName] = None,
    test_size: float = 0.2,
    imbalance_method: Literal["smote", "class_weight", "none"] = "smote",
    random_state: int = 42,
) -> PreparedData:
    """Full pipeline entry point used by Model Training (Phase 5/18).

    Order (no leakage):
      1. detect schema
      2. clean (dedupe, drop missing-target rows)
      3. feature-engineer raw columns
      4. stratified train/test split
      5. fit preprocessor on X_train ONLY, transform both
      6. imbalance handling on the transformed TRAIN split ONLY
    """
    if schema is None:
        schema = detect_dataset_schema(df)

    cleaned_df, _report = clean_dataset(df, schema)
    engineered_df = _engineer(cleaned_df, schema)

    X_train_df, X_test_df, y_train, y_test = train_test_split_stratified(
        engineered_df, schema, test_size=test_size, random_state=random_state
    )

    raw_cols = _raw_feature_columns(schema)
    preprocessor = _build_preprocessor(schema)

    X_train = preprocessor.fit_transform(X_train_df[raw_cols])
    X_test = preprocessor.transform(X_test_df[raw_cols])

    X_train_res, y_train_res = apply_imbalance_handling(
        X_train, y_train.to_numpy(), method=imbalance_method, random_state=random_state
    )

    feature_names = get_output_feature_names(preprocessor)

    return PreparedData(
        X_train=X_train_res,
        X_test=X_test,
        y_train=y_train_res,
        y_test=y_test.to_numpy(),
        preprocessor=preprocessor,
        feature_names=feature_names,
        schema=schema,
        imbalance_method=imbalance_method,
        X_train_features=X_train_df[raw_cols].reset_index(drop=True),
        y_train_original=y_train.to_numpy(),
    )


# ---------------------------------------------------------------------------
# Public helpers for code that must reuse an ALREADY-FITTED preprocessor on new
# data (external validation) without re-fitting anything.
# ---------------------------------------------------------------------------

def engineer_for_schema(df: pd.DataFrame, schema: SchemaName) -> pd.DataFrame:
    """Apply the schema's feature engineering (no fitting involved)."""
    return _engineer(df, schema)


def raw_feature_columns_for_schema(schema: SchemaName) -> list[str]:
    """The engineered columns the schema's preprocessor consumes, in order."""
    return _raw_feature_columns(schema)
