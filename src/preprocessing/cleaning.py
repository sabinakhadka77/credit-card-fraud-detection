"""
src/preprocessing/cleaning.py

Data validation/cleaning for transaction data entering the application
(Section 16 step 2-5, Section 40). Phase 3 needs validate_demo_transactions()
to check the freshly generated 1,000-row sample CSV; later phases (Sample
Data Validation screen, Offline Simulator loader) call the same function so
there is exactly one place that defines "a valid transaction row" — not
duplicated logic per screen.

This module intentionally does NOT silently discard invalid records
(Section 40) — it reports them so the caller can decide what to do.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Optional

import pandas as pd

REQUIRED_TRAINING_COLUMNS = [f"V{i}" for i in range(1, 29)] + ["Time", "Amount", "Class"]


def load_creditcard_dataset(csv_path: Path | str) -> pd.DataFrame:
    """Load the public ML training dataset (Section 11).

    Expects the standard Kaggle "Credit Card Fraud Detection" schema:
    Time, V1..V28 (PCA-transformed features), Amount, Class (0=legit, 1=fraud).
    This is a separate dataset from the application's own transaction
    database — used only for training/evaluating the four ML models, never
    represented as the bank's actual customer transaction history.
    """
    csv_path = Path(csv_path)
    if not csv_path.exists():
        raise FileNotFoundError(
            f"Training dataset not found at {csv_path}. Download the public "
            "'Credit Card Fraud Detection' dataset (Kaggle, ULB Machine "
            "Learning Group) and place it at data/raw/creditcard.csv — see "
            "README > Dataset Setup."
        )
    df = pd.read_csv(csv_path)

    missing = [c for c in REQUIRED_TRAINING_COLUMNS if c not in df.columns]
    if missing:
        raise ValueError(
            f"Training dataset at {csv_path} is missing required columns: {missing}. "
            "Expected the standard Time/V1-V28/Amount/Class schema."
        )
    return df


def clean_creditcard_dataset(df: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    """Clean the training dataset (Section 16 steps 2-5): missing-value
    detection/handling, duplicate removal, dtype validation.

    Returns the cleaned DataFrame plus a report dict describing exactly what
    was found/changed — never silently mutate data without recording it, so
    it can be shown on the Model Training screen and in the report.
    """
    report: dict = {
        "initial_rows": len(df),
        "missing_values_by_column": {},
        "rows_dropped_missing": 0,
        "duplicate_rows_dropped": 0,
        "invalid_dtype_rows_dropped": 0,
        "final_rows": None,
    }

    df = df.copy()

    # Missing-value detection
    missing_counts = df[REQUIRED_TRAINING_COLUMNS].isna().sum()
    report["missing_values_by_column"] = {
        col: int(cnt) for col, cnt in missing_counts.items() if cnt > 0
    }
    before = len(df)
    df = df.dropna(subset=REQUIRED_TRAINING_COLUMNS)
    report["rows_dropped_missing"] = before - len(df)

    # Duplicate detection (exact duplicate rows across all feature columns)
    before = len(df)
    df = df.drop_duplicates(subset=REQUIRED_TRAINING_COLUMNS, keep="first")
    report["duplicate_rows_dropped"] = before - len(df)

    # Data-type validation: every required column must be numeric
    before = len(df)
    for col in REQUIRED_TRAINING_COLUMNS:
        df[col] = pd.to_numeric(df[col], errors="coerce")
    df = df.dropna(subset=REQUIRED_TRAINING_COLUMNS)
    report["invalid_dtype_rows_dropped"] = before - len(df)

    # Class must be strictly 0/1
    df = df[df["Class"].isin([0, 1])]
    df["Class"] = df["Class"].astype(int)

    report["final_rows"] = len(df)
    return df.reset_index(drop=True), report


# Section 14: schema for the application's own 1,000-row demo transaction
# CSV (distinct from REQUIRED_TRAINING_COLUMNS above, which is the public
# creditcard.csv schema used only for model training/evaluation).
REQUIRED_COLUMNS = [
    "transaction_id",
    "customer_id",
    "customer_name",
    "card_last4",
    "amount",
    "transaction_time",
    "merchant",
    "merchant_category",
    "location",
    "transaction_type",
    "device",
    "is_fraud",
]


@dataclass
class ValidationResult:
    total_records: int
    valid_count: int
    invalid_count: int
    duplicate_count: int
    invalid_rows: list[dict] = field(default_factory=list)
    missing_columns: list[str] = field(default_factory=list)

    def summary(self) -> str:
        lines = [
            "Sample Dataset Validation",
            "",
            f"Records: {self.total_records}",
            f"Valid: {self.valid_count}",
            f"Invalid: {self.invalid_count}",
            f"Duplicates: {self.duplicate_count}",
        ]
        return "\n".join(lines)


def _is_valid_amount(value) -> bool:
    try:
        return float(value) > 0
    except (TypeError, ValueError):
        return False


def _is_valid_datetime(value) -> bool:
    if value is None or (isinstance(value, float) and pd.isna(value)):
        return False
    try:
        pd.to_datetime(value)
        return True
    except (ValueError, TypeError):
        return False


def validate_demo_transactions(
    csv_path: Path | str,
    known_customer_ids: Optional[set[str]] = None,
    known_card_last4_by_customer: Optional[dict[str, set[str]]] = None,
) -> ValidationResult:
    """Validate a transaction CSV against the required schema (Section 14/40).

    Args:
        csv_path: path to demo_transactions.csv (or any transaction CSV with
            the same schema, e.g. a re-uploaded sample file).
        known_customer_ids: if provided, flags rows referencing an unknown
            customer_id.
        known_card_last4_by_customer: if provided, flags rows whose
            card_last4 doesn't belong to that customer.

    Returns:
        ValidationResult with counts and the specific invalid rows (never
        silently dropped — Section 40).
    """
    df = pd.read_csv(
        csv_path,
        dtype={
            "transaction_id": str,
            "customer_id": str,
            "card_last4": str,
            "merchant": str,
            "merchant_category": str,
            "location": str,
            "transaction_type": str,
            "device": str,
        },
    )

    missing_columns = [c for c in REQUIRED_COLUMNS if c not in df.columns]
    if missing_columns:
        return ValidationResult(
            total_records=len(df),
            valid_count=0,
            invalid_count=len(df),
            duplicate_count=0,
            missing_columns=missing_columns,
        )

    total = len(df)
    invalid_rows: list[dict] = []
    seen_ids: set[str] = set()
    duplicate_count = 0

    for idx, row in df.iterrows():
        reasons = []

        if pd.isna(row.get("transaction_id")) or str(row["transaction_id"]).strip() == "":
            reasons.append("missing transaction_id")
        elif str(row["transaction_id"]) in seen_ids:
            reasons.append("duplicate transaction_id")
            duplicate_count += 1
        else:
            seen_ids.add(str(row["transaction_id"]))

        for col in ("customer_id", "card_last4", "merchant", "location"):
            if pd.isna(row.get(col)) or str(row[col]).strip() == "":
                reasons.append(f"missing {col}")

        if not _is_valid_amount(row.get("amount")):
            reasons.append("invalid amount")

        if not _is_valid_datetime(row.get("transaction_time")):
            reasons.append("invalid transaction_time")

        if row.get("is_fraud") not in (0, 1, "0", "1"):
            reasons.append("invalid is_fraud flag")

        if known_customer_ids is not None and str(row.get("customer_id")) not in known_customer_ids:
            reasons.append("unknown customer_id")

        if known_card_last4_by_customer is not None:
            cust_id = str(row.get("customer_id"))
            card_last4 = str(row.get("card_last4"))
            valid_cards = known_card_last4_by_customer.get(cust_id, set())
            if valid_cards and card_last4 not in valid_cards:
                reasons.append("unknown card for customer")

        if reasons:
            invalid_rows.append({"row_index": int(idx), "transaction_id": row.get("transaction_id"), "reasons": reasons})

    invalid_count = len(invalid_rows)
    valid_count = total - invalid_count

    return ValidationResult(
        total_records=total,
        valid_count=valid_count,
        invalid_count=invalid_count,
        duplicate_count=duplicate_count,
        invalid_rows=invalid_rows,
        missing_columns=[],
    )
