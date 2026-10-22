"""
src/preprocessing/scaling.py

Builds the scikit-learn ColumnTransformer that turns engineered feature
columns (feature_engineering.py) into a numeric matrix: StandardScaler on
numeric columns, OneHotEncoder on categorical columns.

The FITTED transformer is saved as part of the model's artifact bundle in
Phase 5 (Section 17A) — it is not refit at inference time, only
`.transform()`-ed, so a live transaction is encoded with the exact category
vocabulary and scaling parameters learned during training.
"""

from __future__ import annotations

from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from src.preprocessing.feature_engineering import (
    BANK_CATEGORICAL_FEATURES,
    BANK_NUMERIC_FEATURES,
    CREDITCARD_NUMERIC_FEATURES,
    ENGINEERED_CATEGORICAL_FEATURES,
    ENGINEERED_NUMERIC_FEATURES,
)


def build_bank_transaction_preprocessor() -> ColumnTransformer:
    """ColumnTransformer for the bank_transactions schema (Section 41)."""
    return ColumnTransformer(
        transformers=[
            ("num", StandardScaler(), BANK_NUMERIC_FEATURES),
            (
                "cat",
                OneHotEncoder(handle_unknown="ignore", sparse_output=False),
                BANK_CATEGORICAL_FEATURES,
            ),
        ],
        remainder="drop",
    )


def build_creditcard_preprocessor() -> ColumnTransformer:
    """ColumnTransformer for the creditcard.csv schema. V1-V28 are already
    PCA-scaled by the dataset publisher but are still passed through
    StandardScaler alongside Amount/hour_of_day for consistent magnitude —
    this does not change their meaning, only their scale."""
    numeric_cols = ["hour_of_day"] + [c for c in CREDITCARD_NUMERIC_FEATURES if c != "Time"]
    return ColumnTransformer(
        transformers=[("num", StandardScaler(), numeric_cols)],
        remainder="drop",
    )


def build_engineered_transaction_preprocessor() -> ColumnTransformer:
    """ColumnTransformer for the engineered_transactions schema (Section
    41). Numeric columns here are a mix of raw counts/scores already on a
    sensible scale and log_amount — all still pass through StandardScaler
    for consistent magnitude across features, same treatment as the other
    two schemas."""
    return ColumnTransformer(
        transformers=[
            ("num", StandardScaler(), ENGINEERED_NUMERIC_FEATURES),
            (
                "cat",
                OneHotEncoder(handle_unknown="ignore", sparse_output=False),
                ENGINEERED_CATEGORICAL_FEATURES,
            ),
        ],
        remainder="drop",
    )


def get_output_feature_names(preprocessor: ColumnTransformer) -> list[str]:
    """Human-readable output feature names after fit, e.g.
    'cat__merchant_category_Grocery' — stored in the model meta bundle
    (Section 17A) so a feature-order mismatch can be detected explicitly
    rather than silently mis-aligning columns."""
    return list(preprocessor.get_feature_names_out())
