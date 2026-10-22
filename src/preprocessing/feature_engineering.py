"""
src/preprocessing/feature_engineering.py

Section 41 (Model/Data Compatibility) is the critical constraint this module
exists to satisfy: a model trained on one schema must never receive a
different, incompatible schema at inference time.

Three dataset schemas are supported, and they are kept deliberately separate:

1. "creditcard" schema — the public anonymized Kaggle-style dataset
   (Time, V1..V28, Amount, Class). V1-V28 are PCA components of undisclosed
   original bank features; they cannot be derived from a live transaction's
   merchant/location/device fields. This schema is used ONLY for the
   academic Model Training/Evaluation demonstration (Section 18/19) — a
   model trained on it is never used for live inference, because a live
   transaction has no way to produce V1-V28.

2. "bank_transactions" schema — engineered from fields every transaction
   actually has, however it enters the system: manual entry, the Offline
   Simulator, or CSV replay (Section 15). This is the schema the ACTIVE
   model (Section 20A) is trained and run on, because it is the only schema
   derivable from all three input paths using the same logic.

3. "engineered_transactions" schema — a second public-style evaluation
   dataset (Transaction_ID, Amount, Hour, Merchant_Category,
   Transaction_Type, Country_Type, Card_Present, Distance_From_Home_km,
   Transactions_Last_24h, Failed_Attempts, Device_Trust_Score,
   Account_Age_Days, Previous_Fraud_Count, Merchant_Risk_Score, Is_Fraud).
   Several of its columns (device trust score, prior-fraud count, account
   age, velocity counters) come from account/device history a live
   transaction entering this app has no way to supply, so — like
   "creditcard" — it is used ONLY for offline Model Training/Evaluation
   (Section 18/19), never as the active live-inference model.

engineer_bank_transaction_features() is therefore called from both the
training pipeline (Phase 4/5) and the live fraud-detection engine
(Phase 7) — one function, one definition of "the features", never
duplicated logic per screen (Section 15).
"""

from __future__ import annotations

from typing import Iterable

import numpy as np
import pandas as pd

# ---------------------------------------------------------------------------
# bank_transactions schema
# ---------------------------------------------------------------------------

BANK_NUMERIC_FEATURES = [
    "log_amount",
    "hour_of_day",
    "day_of_week",
    "is_weekend",
    "is_night",
]
BANK_CATEGORICAL_FEATURES = [
    "merchant_category",
    "location",
    "device",
    "transaction_type",
]
BANK_ALL_RAW_INPUT_COLUMNS = [
    "amount",
    "transaction_time",
    "merchant_category",
    "location",
    "device",
    "transaction_type",
]


def engineer_bank_transaction_features(df: pd.DataFrame) -> pd.DataFrame:
    """Add derived numeric columns to a bank-transaction-schema DataFrame.

    Expects: amount, transaction_time (parseable datetime), merchant_category,
    location, device, transaction_type. Categorical columns are left as-is —
    encoding happens in scaling.py's ColumnTransformer, not here, so the same
    raw engineered frame can be fit_transform'd (training) or transform'd
    (single live transaction) through one fitted encoder.

    Works for a full DataFrame (training/replay) or a single-row DataFrame
    (manual transaction / simulator tick) — both go through this identical
    function (Section 15).
    """
    out = df.copy()

    missing = [c for c in BANK_ALL_RAW_INPUT_COLUMNS if c not in out.columns]
    if missing:
        raise ValueError(
            f"engineer_bank_transaction_features: missing required column(s) {missing}. "
            "A transaction from any input path (manual/simulator/CSV) must supply all of "
            f"{BANK_ALL_RAW_INPUT_COLUMNS}."
        )

    amount = pd.to_numeric(out["amount"], errors="coerce")
    out["log_amount"] = np.log1p(amount.clip(lower=0))

    ts = pd.to_datetime(out["transaction_time"], errors="coerce")
    out["hour_of_day"] = ts.dt.hour.fillna(12).astype(int)
    out["day_of_week"] = ts.dt.dayofweek.fillna(0).astype(int)  # 0=Monday
    out["is_weekend"] = out["day_of_week"].isin([5, 6]).astype(int)
    out["is_night"] = out["hour_of_day"].apply(lambda h: 1 if (h <= 4 or h == 23) else 0)

    for col in BANK_CATEGORICAL_FEATURES:
        out[col] = out[col].fillna("Unknown").astype(str)

    return out


def bank_feature_columns() -> list[str]:
    """The exact, ordered set of raw (pre-ColumnTransformer) engineered
    columns fed into the preprocessor — used to build/validate the
    ColumnTransformer in scaling.py."""
    return BANK_NUMERIC_FEATURES + BANK_CATEGORICAL_FEATURES


# ---------------------------------------------------------------------------
# creditcard schema (academic Kaggle-style dataset)
# ---------------------------------------------------------------------------

CREDITCARD_PCA_COLUMNS = [f"V{i}" for i in range(1, 29)]
CREDITCARD_NUMERIC_FEATURES = ["Time", "Amount"] + CREDITCARD_PCA_COLUMNS


def engineer_creditcard_features(df: pd.DataFrame) -> pd.DataFrame:
    """Pass-through + light scaling prep for the creditcard.csv schema.

    V1-V28 are already PCA-transformed by the dataset publisher, so no
    further feature engineering is applied to them. Time is converted from
    "seconds since first transaction in dataset" to hour-of-day, which is
    more model-friendly and mirrors hour_of_day used in the bank schema
    (still a SEPARATE feature space — Section 41 — never mixed with it).
    """
    missing = [c for c in CREDITCARD_NUMERIC_FEATURES if c not in df.columns]
    if missing:
        raise ValueError(f"engineer_creditcard_features: missing required column(s) {missing}.")

    out = df.copy()
    out["hour_of_day"] = ((out["Time"] // 3600) % 24).astype(int)
    return out


def creditcard_feature_columns() -> list[str]:
    return ["hour_of_day", "Amount"] + CREDITCARD_PCA_COLUMNS


# ---------------------------------------------------------------------------
# engineered_transactions schema (second public-style evaluation dataset)
# ---------------------------------------------------------------------------

ENGINEERED_NUMERIC_FEATURES = [
    "log_amount",
    "Hour",
    "Card_Present",
    "Distance_From_Home_km",
    "Transactions_Last_24h",
    "Failed_Attempts",
    "Device_Trust_Score",
    "Account_Age_Days",
    "Previous_Fraud_Count",
    "Merchant_Risk_Score",
]
ENGINEERED_CATEGORICAL_FEATURES = [
    "Merchant_Category",
    "Transaction_Type",
    "Country_Type",
]
ENGINEERED_ALL_RAW_INPUT_COLUMNS = [
    "Amount",
    "Hour",
    "Merchant_Category",
    "Transaction_Type",
    "Country_Type",
    "Card_Present",
    "Distance_From_Home_km",
    "Transactions_Last_24h",
    "Failed_Attempts",
    "Device_Trust_Score",
    "Account_Age_Days",
    "Previous_Fraud_Count",
    "Merchant_Risk_Score",
]


def engineer_engineered_transaction_features(df: pd.DataFrame) -> pd.DataFrame:
    """Add derived numeric columns to an engineered_transactions-schema
    DataFrame. Most columns here already arrive pre-engineered by the
    dataset publisher (risk scores, velocity counters, trust scores); the
    only transformation applied is log1p on Amount, for consistency with
    the other two schemas' amount handling.
    """
    out = df.copy()

    missing = [c for c in ENGINEERED_ALL_RAW_INPUT_COLUMNS if c not in out.columns]
    if missing:
        raise ValueError(
            f"engineer_engineered_transaction_features: missing required column(s) {missing}."
        )

    amount = pd.to_numeric(out["Amount"], errors="coerce")
    out["log_amount"] = np.log1p(amount.clip(lower=0))

    for col in ENGINEERED_CATEGORICAL_FEATURES:
        out[col] = out[col].fillna("Unknown").astype(str)

    return out


def engineered_feature_columns() -> list[str]:
    return ENGINEERED_NUMERIC_FEATURES + ENGINEERED_CATEGORICAL_FEATURES
