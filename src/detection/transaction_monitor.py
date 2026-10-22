"""
src/detection/transaction_monitor.py

Phase 8 — read-side support for the Live Transaction Monitor screen
(Section 21) and the sample-data verification panel (Section 39).

This module is deliberately read-only / stateless: it never predicts or
writes anything itself (that is `fraud_detector.process_transaction()`,
Phase 7, called by the simulator worker or the manual "New Transaction"
form). It exists so the Live Monitor UI (Phase 10) and the Offline
Simulator (this phase) can both ask the same two questions in one place:

    1. "What has actually happened recently, across all customers?"
       -> recent_transactions_feed()
    2. "Where are we in the 1,000-sample demo run?"
       -> demo_simulation_stats()   (Section 39 — all numbers computed
          dynamically from the database + the CSV, never hard-coded)
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import pandas as pd

from config.settings import DEMO_TRANSACTIONS_PATH
from src.database import crud
from src.preprocessing.cleaning import validate_demo_transactions
from src.utils.formatting import format_currency

DbPath = Optional[object]


# ---------------------------------------------------------------------------
# Dataset <-> database sync check
#
# The Offline Simulator (Section 22) replays demo_transactions.csv row by
# row, resolving each row's (customer_id, card_last4) against the CURRENT
# `cards` table. Those only stay in sync if the CSV was generated FROM the
# customers/cards that are actually in the database right now
# (scripts/generate_demo_data.py's run() always does both together). If
# the CSV predates the current customers/cards (e.g. a fresh checkout that
# ships a sample CSV but never ships a database, or an admin who reset/
# edited customers after the CSV was generated), every row referencing a
# card that isn't there fails validation in fraud_detector -- not a bug in
# the validation itself, just a genuinely out-of-sync dataset. Checking
# this BEFORE starting a 1,000-row run gives one clear, actionable message
# instead of up to 1,000 near-identical "No card found" log lines.
# ---------------------------------------------------------------------------

@dataclass
class DatasetSyncStatus:
    total_rows: int
    valid_rows: int
    invalid_rows: int
    sample_invalid_reasons: list[str]

    @property
    def is_synced(self) -> bool:
        return self.total_rows > 0 and self.invalid_rows == 0

    @property
    def is_completely_out_of_sync(self) -> bool:
        """Every single row fails -- almost always means customers/cards
        haven't been generated at all yet (Section 12), not a few stray
        mismatches."""
        return self.total_rows > 0 and self.valid_rows == 0


def check_dataset_sync(csv_path=DEMO_TRANSACTIONS_PATH, db_path: DbPath = None) -> DatasetSyncStatus:
    """Validate demo_transactions.csv against the customers/cards that
    exist in the database RIGHT NOW (Section 12/39). Reuses the same
    validator scripts/generate_demo_data.py runs right after generating
    data, so there is exactly one definition of "does this dataset match
    this database" in the codebase."""
    known_customer_ids = {c["customer_id"] for c in crud.list_customers(db_path=db_path)}
    known_card_last4_by_customer: dict[str, set[str]] = {}
    for card in crud.list_all_cards(db_path=db_path):
        known_card_last4_by_customer.setdefault(card["customer_id"], set()).add(card["last_four_digits"])

    result = validate_demo_transactions(
        csv_path,
        known_customer_ids=known_customer_ids,
        known_card_last4_by_customer=known_card_last4_by_customer,
    )
    sample_reasons = []
    for row in result.invalid_rows[:5]:
        sample_reasons.extend(row["reasons"])

    return DatasetSyncStatus(
        total_rows=result.total_records,
        valid_rows=result.valid_count,
        invalid_rows=result.invalid_count,
        sample_invalid_reasons=sample_reasons,
    )


# ---------------------------------------------------------------------------
# Section 21: Live Transaction Monitor feed
# ---------------------------------------------------------------------------

@dataclass
class MonitorRow:
    """One row of the Live Transaction Monitor table (Section 21):

        TIME   CUSTOMER   AMOUNT   RISK   STATUS
    """
    transaction_id: str
    time: str
    customer_name: str
    customer_id: str
    amount: float
    amount_display: str
    risk_level: Optional[str]
    status: str
    fraud_probability: Optional[float]


def recent_transactions_feed(limit: int = 50, db_path: DbPath = None) -> list[MonitorRow]:
    """Most recent transactions across ALL customers, newest first — the
    data behind the Live Transaction Monitor table (Section 21). Customer
    names are resolved and displayed, never bare customer_id (Section 7).
    """
    rows = crud.list_transactions(limit=limit, db_path=db_path)

    # Small in-memory cache so a burst of rows for the same customer
    # (typical during simulation) doesn't re-query per row.
    customer_cache: dict[str, dict] = {}

    def _customer_name(cid: str) -> str:
        if cid not in customer_cache:
            customer_cache[cid] = crud.get_customer(cid, db_path=db_path) or {}
        return customer_cache[cid].get("full_name", cid)

    feed = []
    for r in rows:
        feed.append(
            MonitorRow(
                transaction_id=r["transaction_id"],
                time=r["transaction_time"],
                customer_name=_customer_name(r["customer_id"]),
                customer_id=r["customer_id"],
                amount=r["amount"],
                amount_display=format_currency(r["amount"]),
                risk_level=r.get("risk_level"),
                status=r["status"],
                fraud_probability=r.get("fraud_probability"),
            )
        )
    return feed


# ---------------------------------------------------------------------------
# Section 39: dynamically-computed sample-simulation statistics
# ---------------------------------------------------------------------------

@dataclass
class DemoSimulationStats:
    sample_loaded: int
    legitimate: int
    fraud: int
    processed: int
    remaining: int
    detected_high_risk: int  # HIGH or CRITICAL predictions among processed sample rows

    # --- Ground truth vs. model prediction (doc: these are NOT the same
    # thing and must be reported separately for the Model Evaluation
    # chapter). Computed only over PROCESSED rows, since a row that hasn't
    # been predicted yet has nothing to compare. ---------------------
    predicted_fraud: int = 0     # model prediction == 1, among processed rows
    true_positives: int = 0      # ground truth fraud AND model predicted fraud
    false_positives: int = 0     # ground truth legitimate BUT model predicted fraud
    false_negatives: int = 0     # ground truth fraud BUT model predicted legitimate

    def summary(self) -> str:
        return (
            "Sample Transactions Loaded: {sample_loaded}\n\n"
            "Legitimate: {legitimate}\n"
            "Fraud/Suspicious (ground truth): {fraud}\n\n"
            "Processed: {processed}\n"
            "Remaining: {remaining}\n\n"
            "Detected as High Risk: {detected_high_risk}\n\n"
            "--- Ground truth vs. model prediction (processed rows only) ---\n"
            "Predicted Fraud: {predicted_fraud}\n"
            "True Positives: {true_positives}\n"
            "False Positives: {false_positives}\n"
            "False Negatives: {false_negatives}"
        ).format(**self.__dict__)


def demo_simulation_stats(
    csv_path=DEMO_TRANSACTIONS_PATH, db_path: DbPath = None
) -> DemoSimulationStats:
    """Compute Section 39's verification panel numbers dynamically — never
    hard-coded. "Processed" = how many of the CSV's transaction_ids already
    exist in the `transactions` table (i.e. have gone through the detection
    engine, whether via the simulator or a manual re-entry using the same
    id). "Detected as High Risk" counts HIGH/CRITICAL among those.
    """
    df = pd.read_csv(csv_path, dtype={"transaction_id": str, "is_fraud": str})
    total = len(df)
    fraud = int((df["is_fraud"].astype(str) == "1").sum())
    legitimate = total - fraud
    ground_truth_by_txn = dict(zip(df["transaction_id"], df["is_fraud"].astype(str) == "1"))

    processed = 0
    detected_high_risk = 0
    predicted_fraud = 0
    true_positives = 0
    false_positives = 0
    false_negatives = 0
    for txn_id in df["transaction_id"]:
        txn = crud.get_transaction(txn_id, db_path=db_path)
        if txn is None:
            continue
        processed += 1
        pred = crud.get_latest_prediction_for_transaction(txn_id, db_path=db_path)
        if pred is None:
            continue
        if pred["risk_level"] in ("HIGH", "CRITICAL"):
            detected_high_risk += 1

        is_actually_fraud = ground_truth_by_txn.get(txn_id, False)
        predicted_as_fraud = pred["prediction"] == 1
        if predicted_as_fraud:
            predicted_fraud += 1
        if is_actually_fraud and predicted_as_fraud:
            true_positives += 1
        elif (not is_actually_fraud) and predicted_as_fraud:
            false_positives += 1
        elif is_actually_fraud and not predicted_as_fraud:
            false_negatives += 1

    return DemoSimulationStats(
        sample_loaded=total,
        legitimate=legitimate,
        fraud=fraud,
        processed=processed,
        remaining=total - processed,
        detected_high_risk=detected_high_risk,
        predicted_fraud=predicted_fraud,
        true_positives=true_positives,
        false_positives=false_positives,
        false_negatives=false_negatives,
    )
