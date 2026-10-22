"""
src/database/crud.py

All database read/write operations for the application. Every UI screen and
the fraud detection engine go through these functions rather than writing
raw SQL inline — keeps queries parameterized (Section 35: no SQL injection)
and testable in isolation (Section 38).

Every function accepts an optional db_path so tests can point at a temp/
in-memory database instead of the real one (Section 38).
"""

from __future__ import annotations

import json
import sqlite3
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Optional

from src.database.connection import get_connection

DbPath = Optional[Path | str]


def _now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def _row_to_dict(row: Optional[sqlite3.Row]) -> Optional[dict[str, Any]]:
    return dict(row) if row is not None else None


def _rows_to_dicts(rows: list[sqlite3.Row]) -> list[dict[str, Any]]:
    return [dict(r) for r in rows]


# ---------------------------------------------------------------------------
# users
# ---------------------------------------------------------------------------

def create_user(
    username: str,
    password_hash: str,
    role: str,
    customer_id: Optional[str] = None,
    status: str = "active",
    must_change_password: bool = False,
    db_path: DbPath = None,
) -> int:
    """Insert a user. `password_hash` must already be hashed — see
    src/utils/security.py::hash_password(). Never pass a plaintext password.
    `must_change_password=True` forces a password change on next login
    before anything else is usable (used for the default admin account —
    doc item 10)."""
    conn = get_connection(db_path)
    try:
        cur = conn.execute(
            """
            INSERT INTO users (username, password_hash, role, customer_id, status, must_change_password, created_at)
            VALUES (?, ?, ?, ?, ?, ?, ?)
            """,
            (username, password_hash, role, customer_id, status, int(must_change_password), _now()),
        )
        conn.commit()
        return cur.lastrowid
    finally:
        conn.close()


def get_user_for_customer(customer_id: str, db_path: DbPath = None) -> Optional[dict]:
    """The login account linked to a customer record (None if they have none yet)."""
    conn = get_connection(db_path)
    try:
        row = conn.execute(
            "SELECT * FROM users WHERE customer_id = ? AND role = 'customer' ORDER BY id LIMIT 1",
            (customer_id,),
        ).fetchone()
        return _row_to_dict(row)
    finally:
        conn.close()


def get_user_by_username(username: str, db_path: DbPath = None) -> Optional[dict]:
    conn = get_connection(db_path)
    try:
        row = conn.execute(
            "SELECT * FROM users WHERE username = ?", (username,)
        ).fetchone()
        return _row_to_dict(row)
    finally:
        conn.close()


def set_password(username: str, new_password_hash: str, db_path: DbPath = None) -> bool:
    """Update a user's password hash and clear must_change_password. Never
    pass a plaintext password -- hash it first (src.utils.security)."""
    conn = get_connection(db_path)
    try:
        cur = conn.execute(
            "UPDATE users SET password_hash = ?, must_change_password = 0 WHERE username = ?",
            (new_password_hash, username),
        )
        conn.commit()
        return cur.rowcount > 0
    finally:
        conn.close()


def get_user_by_id(user_id: int, db_path: DbPath = None) -> Optional[dict]:
    conn = get_connection(db_path)
    try:
        row = conn.execute("SELECT * FROM users WHERE id = ?", (user_id,)).fetchone()
        return _row_to_dict(row)
    finally:
        conn.close()


def record_failed_login(username: str, lockout_threshold: int, lockout_minutes: int, db_path: DbPath = None) -> dict:
    """Section 11: increment `failed_login_attempts`; once it reaches
    `lockout_threshold`, set `locked_until` `lockout_minutes` from now and
    reset the counter. Returns the updated user row (or None if the
    username doesn't exist — callers should already have checked this and
    give the same generic "invalid username or password" message either
    way, to avoid revealing which usernames exist)."""
    conn = get_connection(db_path)
    try:
        row = conn.execute("SELECT * FROM users WHERE username = ?", (username,)).fetchone()
        if row is None:
            return None
        attempts = row["failed_login_attempts"] + 1
        locked_until = None
        if attempts >= lockout_threshold:
            locked_until = (datetime.now(timezone.utc)).isoformat(timespec="seconds")
            # Store as an ISO timestamp `lockout_minutes` in the future.
            from datetime import timedelta

            locked_until = (
                datetime.now(timezone.utc) + timedelta(minutes=lockout_minutes)
            ).isoformat(timespec="seconds")
            attempts = 0
        conn.execute(
            "UPDATE users SET failed_login_attempts = ?, locked_until = ? WHERE username = ?",
            (attempts, locked_until, username),
        )
        conn.commit()
        return _row_to_dict(conn.execute("SELECT * FROM users WHERE username = ?", (username,)).fetchone())
    finally:
        conn.close()


def record_successful_login(username: str, db_path: DbPath = None) -> None:
    """Reset the failed-attempt counter/lockout and stamp last_login (Section 11)."""
    conn = get_connection(db_path)
    try:
        conn.execute(
            "UPDATE users SET failed_login_attempts = 0, locked_until = NULL, last_login = ? WHERE username = ?",
            (_now(), username),
        )
        conn.commit()
    finally:
        conn.close()


def list_users(db_path: DbPath = None) -> list[dict]:
    conn = get_connection(db_path)
    try:
        rows = conn.execute("SELECT * FROM users ORDER BY username").fetchall()
        return _rows_to_dicts(rows)
    finally:
        conn.close()


# ---------------------------------------------------------------------------
# customers
# ---------------------------------------------------------------------------

def create_customer(
    customer_id: str,
    full_name: str,
    email: str = "",
    phone: str = "",
    address: str = "",
    account_number_masked: str = "",
    status: str = "active",
    db_path: DbPath = None,
) -> str:
    conn = get_connection(db_path)
    try:
        conn.execute(
            """
            INSERT INTO customers
                (customer_id, full_name, email, phone, address, account_number_masked, status, created_at)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (customer_id, full_name, email, phone, address, account_number_masked, status, _now()),
        )
        conn.commit()
        return customer_id
    finally:
        conn.close()


def get_customer(customer_id: str, db_path: DbPath = None) -> Optional[dict]:
    conn = get_connection(db_path)
    try:
        row = conn.execute(
            "SELECT * FROM customers WHERE customer_id = ?", (customer_id,)
        ).fetchone()
        return _row_to_dict(row)
    finally:
        conn.close()


def list_customers(status: Optional[str] = None, db_path: DbPath = None) -> list[dict]:
    conn = get_connection(db_path)
    try:
        if status:
            rows = conn.execute(
                "SELECT * FROM customers WHERE status = ? ORDER BY full_name", (status,)
            ).fetchall()
        else:
            rows = conn.execute("SELECT * FROM customers ORDER BY full_name").fetchall()
        return _rows_to_dicts(rows)
    finally:
        conn.close()


def search_customers(query: str, db_path: DbPath = None) -> list[dict]:
    """Search by name, customer_id, email, or phone (Section 30)."""
    conn = get_connection(db_path)
    try:
        like = f"%{query}%"
        rows = conn.execute(
            """
            SELECT * FROM customers
            WHERE full_name LIKE ? OR customer_id LIKE ? OR email LIKE ? OR phone LIKE ?
            ORDER BY full_name
            """,
            (like, like, like, like),
        ).fetchall()
        return _rows_to_dicts(rows)
    finally:
        conn.close()


def update_customer(customer_id: str, db_path: DbPath = None, **fields: Any) -> bool:
    """Update any subset of: full_name, email, phone, address,
    account_number_masked, status."""
    allowed = {"full_name", "email", "phone", "address", "account_number_masked", "status"}
    updates = {k: v for k, v in fields.items() if k in allowed}
    if not updates:
        return False

    conn = get_connection(db_path)
    try:
        set_clause = ", ".join(f"{k} = ?" for k in updates)
        params = list(updates.values()) + [customer_id]
        cur = conn.execute(
            f"UPDATE customers SET {set_clause} WHERE customer_id = ?", params
        )
        conn.commit()
        return cur.rowcount > 0
    finally:
        conn.close()


def deactivate_customer(customer_id: str, db_path: DbPath = None) -> bool:
    return update_customer(customer_id, db_path=db_path, status="inactive")


# ---------------------------------------------------------------------------
# cards
# ---------------------------------------------------------------------------

def create_card(
    card_id: str,
    customer_id: str,
    last_four_digits: str,
    card_type: str,
    issue_date: str = "",
    expiry_date: str = "",
    status: str = "active",
    db_path: DbPath = None,
) -> str:
    conn = get_connection(db_path)
    try:
        conn.execute(
            """
            INSERT INTO cards
                (card_id, customer_id, last_four_digits, card_type, issue_date, expiry_date, status)
            VALUES (?, ?, ?, ?, ?, ?, ?)
            """,
            (card_id, customer_id, last_four_digits, card_type, issue_date, expiry_date, status),
        )
        conn.commit()
        return card_id
    finally:
        conn.close()


def get_card(card_id: str, db_path: DbPath = None) -> Optional[dict]:
    conn = get_connection(db_path)
    try:
        row = conn.execute("SELECT * FROM cards WHERE card_id = ?", (card_id,)).fetchone()
        return _row_to_dict(row)
    finally:
        conn.close()


def list_cards_for_customer(customer_id: str, db_path: DbPath = None) -> list[dict]:
    conn = get_connection(db_path)
    try:
        rows = conn.execute(
            "SELECT * FROM cards WHERE customer_id = ? ORDER BY card_id", (customer_id,)
        ).fetchall()
        return _rows_to_dicts(rows)
    finally:
        conn.close()


def update_card_status(card_id: str, status: str, db_path: DbPath = None) -> bool:
    conn = get_connection(db_path)
    try:
        cur = conn.execute("UPDATE cards SET status = ? WHERE card_id = ?", (status, card_id))
        conn.commit()
        return cur.rowcount > 0
    finally:
        conn.close()


def list_all_cards(status: Optional[str] = None, db_path: DbPath = None) -> list[dict]:
    """All cards across every customer (Section 8 admin card management),
    each row enriched with the owning customer's name so a list screen
    never shows a bare customer_id (Section 7)."""
    conn = get_connection(db_path)
    try:
        query = """
            SELECT c.*, cu.full_name AS customer_name
            FROM cards c
            JOIN customers cu ON cu.customer_id = c.customer_id
        """
        params: list[Any] = []
        if status:
            query += " WHERE c.status = ?"
            params.append(status)
        query += " ORDER BY cu.full_name, c.card_id"
        rows = conn.execute(query, params).fetchall()
        return _rows_to_dicts(rows)
    finally:
        conn.close()


# ---------------------------------------------------------------------------
# transactions
# ---------------------------------------------------------------------------

def create_transaction(
    transaction_id: str,
    customer_id: str,
    card_id: str,
    amount: float,
    transaction_time: str,
    merchant: str = "",
    merchant_category: str = "",
    location: str = "",
    transaction_type: str = "",
    device: str = "",
    ip_address: Optional[str] = None,
    country: Optional[str] = None,
    network_type: Optional[str] = None,
    status: str = "PENDING",
    source_time: Optional[str] = None,
    db_path: DbPath = None,
) -> str:
    conn = get_connection(db_path)
    try:
        conn.execute(
            """
            INSERT INTO transactions
                (transaction_id, customer_id, card_id, amount, transaction_time, source_time,
                 merchant, merchant_category, location, transaction_type, device,
                 ip_address, country, network_type, status, created_at)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                transaction_id, customer_id, card_id, amount, transaction_time, source_time,
                merchant, merchant_category, location, transaction_type, device,
                ip_address, country, network_type, status, _now(),
            ),
        )
        conn.commit()
        return transaction_id
    finally:
        conn.close()


def get_transaction(transaction_id: str, db_path: DbPath = None) -> Optional[dict]:
    conn = get_connection(db_path)
    try:
        row = conn.execute(
            "SELECT * FROM transactions WHERE transaction_id = ?", (transaction_id,)
        ).fetchone()
        return _row_to_dict(row)
    finally:
        conn.close()


def update_transaction_status(transaction_id: str, status: str, db_path: DbPath = None) -> bool:
    conn = get_connection(db_path)
    try:
        cur = conn.execute(
            "UPDATE transactions SET status = ? WHERE transaction_id = ?", (status, transaction_id)
        )
        conn.commit()
        return cur.rowcount > 0
    finally:
        conn.close()


def list_transactions(
    customer_id: Optional[str] = None,
    date_from: Optional[str] = None,
    date_to: Optional[str] = None,
    min_amount: Optional[float] = None,
    max_amount: Optional[float] = None,
    status: Optional[str] = None,
    risk_level: Optional[str] = None,
    limit: int = 100,
    offset: int = 0,
    db_path: DbPath = None,
) -> list[dict]:
    """Filtered, paginated transaction listing (Section 31).

    risk_level filters via a join against the latest fraud_predictions row
    for each transaction.
    """
    conn = get_connection(db_path)
    try:
        clauses = []
        params: list[Any] = []

        base = """
            SELECT t.*,
                   (SELECT fp.risk_level FROM fraud_predictions fp
                     WHERE fp.transaction_id = t.transaction_id
                     ORDER BY fp.predicted_at DESC LIMIT 1) AS risk_level,
                   (SELECT fp.fraud_probability FROM fraud_predictions fp
                     WHERE fp.transaction_id = t.transaction_id
                     ORDER BY fp.predicted_at DESC LIMIT 1) AS fraud_probability
            FROM transactions t
        """

        if customer_id:
            clauses.append("t.customer_id = ?")
            params.append(customer_id)
        if date_from:
            clauses.append("t.transaction_time >= ?")
            params.append(date_from)
        if date_to:
            clauses.append("t.transaction_time <= ?")
            params.append(date_to)
        if min_amount is not None:
            clauses.append("t.amount >= ?")
            params.append(min_amount)
        if max_amount is not None:
            clauses.append("t.amount <= ?")
            params.append(max_amount)
        if status:
            clauses.append("t.status = ?")
            params.append(status)

        query = base
        if clauses:
            query += " WHERE " + " AND ".join(clauses)
        if risk_level:
            # Applied as HAVING-style filter since risk_level is a subquery column
            query = f"SELECT * FROM ({query}) WHERE risk_level = ?"
            params.append(risk_level)

        query += " ORDER BY transaction_time DESC LIMIT ? OFFSET ?"
        params.extend([limit, offset])

        rows = conn.execute(query, params).fetchall()
        return _rows_to_dicts(rows)
    finally:
        conn.close()


def count_transactions(db_path: DbPath = None) -> int:
    conn = get_connection(db_path)
    try:
        return conn.execute("SELECT COUNT(*) FROM transactions").fetchone()[0]
    finally:
        conn.close()


def list_customer_transactions_before(
    customer_id: str, before_time: str, limit: int = 500, db_path: DbPath = None
) -> list[dict]:
    """A customer's own transaction history strictly BEFORE `before_time`,
    most recent first — the data behind behavioral profiling and velocity
    checks (Section 26A). Always excludes the transaction currently being
    evaluated so a transaction is never compared against a baseline that
    includes itself."""
    conn = get_connection(db_path)
    try:
        rows = conn.execute(
            """
            SELECT * FROM transactions
            WHERE customer_id = ? AND transaction_time < ?
            ORDER BY transaction_time DESC
            LIMIT ?
            """,
            (customer_id, before_time, limit),
        ).fetchall()
        return _rows_to_dicts(rows)
    finally:
        conn.close()


def count_confirmed_fraud_for_customer(customer_id: str, db_path: DbPath = None) -> int:
    """How many of this customer's fraud cases have been investigator-
    confirmed as fraud (Section 26A "previous fraud count")."""
    conn = get_connection(db_path)
    try:
        row = conn.execute(
            "SELECT COUNT(*) FROM fraud_cases WHERE customer_id = ? AND status = 'Confirmed Fraud'",
            (customer_id,),
        ).fetchone()
        return row[0]
    finally:
        conn.close()


# ---------------------------------------------------------------------------
# fraud_predictions
# ---------------------------------------------------------------------------

def _decode_reasons(row_dict: Optional[dict]) -> Optional[dict]:
    """`reasons` is stored as a JSON string; decode it back to a list for
    callers (Section 26A explainability). Leaves an empty list if NULL/blank
    or malformed rather than raising, since this is display-only data."""
    if row_dict is None:
        return None
    raw = row_dict.get("reasons")
    if raw:
        try:
            row_dict["reasons"] = json.loads(raw)
        except (ValueError, TypeError):
            row_dict["reasons"] = []
    else:
        row_dict["reasons"] = []
    return row_dict


def create_fraud_prediction(
    transaction_id: str,
    model_name: str,
    prediction: int,
    fraud_probability: float,
    risk_level: str,
    rule_score: Optional[float] = None,
    reasons: Optional[list[str]] = None,
    db_path: DbPath = None,
) -> int:
    """`fraud_probability` is the model's own, unmodified score (Section 26A
    — always what Model Evaluation reports on). `rule_score` is the
    optional rule-adjusted score (fraud_probability + capped behavioral/
    velocity/device/location adjustment) that risk_level is actually based
    on; `reasons` is the plain-English explanation list shown to
    investigators ("Why was this transaction flagged?")."""
    conn = get_connection(db_path)
    try:
        cur = conn.execute(
            """
            INSERT INTO fraud_predictions
                (transaction_id, model_name, prediction, fraud_probability, rule_score, reasons, risk_level, predicted_at)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                transaction_id, model_name, prediction, fraud_probability,
                rule_score, json.dumps(reasons or []), risk_level, _now(),
            ),
        )
        conn.commit()
        return cur.lastrowid
    finally:
        conn.close()


def get_latest_prediction_for_transaction(transaction_id: str, db_path: DbPath = None) -> Optional[dict]:
    conn = get_connection(db_path)
    try:
        row = conn.execute(
            """
            SELECT * FROM fraud_predictions WHERE transaction_id = ?
            ORDER BY predicted_at DESC LIMIT 1
            """,
            (transaction_id,),
        ).fetchone()
        return _decode_reasons(_row_to_dict(row))
    finally:
        conn.close()


def list_predictions_for_transaction(transaction_id: str, db_path: DbPath = None) -> list[dict]:
    conn = get_connection(db_path)
    try:
        rows = conn.execute(
            "SELECT * FROM fraud_predictions WHERE transaction_id = ? ORDER BY predicted_at",
            (transaction_id,),
        ).fetchall()
        return [_decode_reasons(d) for d in _rows_to_dicts(rows)]
    finally:
        conn.close()


# ---------------------------------------------------------------------------
# fraud_cases
# ---------------------------------------------------------------------------

def create_fraud_case(
    transaction_id: str,
    customer_id: str,
    fraud_probability: float,
    risk_level: str,
    status: str = "Pending",
    source: str = "ML_DETECTED",
    reasons: Optional[list[str]] = None,
    model_prediction: Optional[int] = None,
    db_path: DbPath = None,
) -> int:
    """`source` distinguishes an ML-generated alert from a customer's own
    "Report Unauthorized Transaction" submission (Section 7's fraud
    reporting workflow). `model_prediction` snapshots what the model said
    at the moment the case was opened, so it can later be compared against
    `actual_outcome` once an investigator resolves the case — the
    model-prediction-vs-investigated-outcome feedback loop."""
    conn = get_connection(db_path)
    try:
        now = _now()
        cur = conn.execute(
            """
            INSERT INTO fraud_cases
                (transaction_id, customer_id, fraud_probability, risk_level, status,
                 source, reasons, model_prediction, created_at, updated_at)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                transaction_id, customer_id, fraud_probability, risk_level, status,
                source, json.dumps(reasons or []), model_prediction, now, now,
            ),
        )
        conn.commit()
        return cur.lastrowid
    finally:
        conn.close()


def get_fraud_case(case_id: int, db_path: DbPath = None) -> Optional[dict]:
    conn = get_connection(db_path)
    try:
        row = conn.execute("SELECT * FROM fraud_cases WHERE case_id = ?", (case_id,)).fetchone()
        return _decode_reasons(_row_to_dict(row))
    finally:
        conn.close()


def list_fraud_cases(
    status: Optional[str] = None,
    customer_id: Optional[str] = None,
    source: Optional[str] = None,
    db_path: DbPath = None,
) -> list[dict]:
    conn = get_connection(db_path)
    try:
        clauses, params = [], []
        if status:
            clauses.append("status = ?")
            params.append(status)
        if customer_id:
            clauses.append("customer_id = ?")
            params.append(customer_id)
        if source:
            clauses.append("source = ?")
            params.append(source)
        query = "SELECT * FROM fraud_cases"
        if clauses:
            query += " WHERE " + " AND ".join(clauses)
        query += " ORDER BY created_at DESC"
        rows = conn.execute(query, params).fetchall()
        return [_decode_reasons(d) for d in _rows_to_dicts(rows)]
    finally:
        conn.close()


# A case status resolves to a definite actual_outcome only once an
# investigator confirms fraud or marks it a false positive (Section 8's
# feedback loop). Other statuses (Pending, Under Review, Resolved-without-
# a-verdict) leave actual_outcome NULL — there is nothing to compare yet.
_STATUS_TO_ACTUAL_OUTCOME = {
    "Confirmed Fraud": "FRAUD",
    "False Positive": "LEGITIMATE",
}


def update_fraud_case_status(
    case_id: int, status: str, investigator_notes: Optional[str] = None, db_path: DbPath = None
) -> bool:
    """Advances a case's status. When the new status is a final verdict
    ('Confirmed Fraud' / 'False Positive'), also stamps `actual_outcome` so
    it can be compared against the `model_prediction` captured when the
    case was opened (Section 8/18 feedback loop)."""
    actual_outcome = _STATUS_TO_ACTUAL_OUTCOME.get(status)
    conn = get_connection(db_path)
    try:
        set_clauses = ["status = ?", "updated_at = ?"]
        params: list[Any] = [status, _now()]
        if investigator_notes is not None:
            set_clauses.append("investigator_notes = ?")
            params.append(investigator_notes)
        if actual_outcome is not None:
            set_clauses.append("actual_outcome = ?")
            params.append(actual_outcome)
        params.append(case_id)
        cur = conn.execute(
            f"UPDATE fraud_cases SET {', '.join(set_clauses)} WHERE case_id = ?", params
        )
        conn.commit()
        return cur.rowcount > 0
    finally:
        conn.close()


# ---------------------------------------------------------------------------
# fraud_case_notes (audit trail — Section 10 / 28)
# ---------------------------------------------------------------------------

def add_fraud_case_note(
    case_id: int, investigator_username: str, note_text: str, db_path: DbPath = None
) -> int:
    conn = get_connection(db_path)
    try:
        cur = conn.execute(
            """
            INSERT INTO fraud_case_notes (case_id, investigator_username, note_text, created_at)
            VALUES (?, ?, ?, ?)
            """,
            (case_id, investigator_username, note_text, _now()),
        )
        conn.execute(
            "UPDATE fraud_cases SET updated_at = ? WHERE case_id = ?", (_now(), case_id)
        )
        conn.commit()
        return cur.lastrowid
    finally:
        conn.close()


def list_notes_for_case(case_id: int, db_path: DbPath = None) -> list[dict]:
    conn = get_connection(db_path)
    try:
        rows = conn.execute(
            "SELECT * FROM fraud_case_notes WHERE case_id = ? ORDER BY created_at", (case_id,)
        ).fetchall()
        return _rows_to_dicts(rows)
    finally:
        conn.close()


# ---------------------------------------------------------------------------
# model_training_runs
# ---------------------------------------------------------------------------

def get_next_model_version(model_name: str, db_path: DbPath = None) -> int:
    """The version number the NEXT training run for `model_name` will get
    (model versioning — doc item 6). Read-only; record_training_run() does
    its own equivalent computation atomically at insert time."""
    conn = get_connection(db_path)
    try:
        return conn.execute(
            "SELECT COALESCE(MAX(version), 0) + 1 FROM model_training_runs WHERE model_name = ?",
            (model_name,),
        ).fetchone()[0]
    finally:
        conn.close()


def record_training_run(
    model_name: str,
    dataset_name: str,
    accuracy: float,
    precision_score: float,
    recall: float,
    f1_score: float,
    roc_auc: float,
    pr_auc: float,
    training_duration: float,
    model_path: str,
    db_path: DbPath = None,
    schema_name: str = "bank_transactions",
) -> tuple[int, int]:
    """Insert a training run, auto-incrementing `version` per model_name
    (model versioning — doc item 6). Returns (training_id, version).
    `schema_name` records which dataset schema the run used — only
    'bank_transactions' runs can ever be activated for live prediction."""
    conn = get_connection(db_path)
    try:
        next_version = (
            conn.execute(
                "SELECT COALESCE(MAX(version), 0) + 1 FROM model_training_runs WHERE model_name = ?",
                (model_name,),
            ).fetchone()[0]
        )
        cur = conn.execute(
            """
            INSERT INTO model_training_runs
                (model_name, version, dataset_name, training_date, accuracy, precision_score, recall,
                 f1_score, roc_auc, pr_auc, training_duration, model_path, is_active, schema_name)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 0, ?)
            """,
            (
                model_name, next_version, dataset_name, _now(), accuracy, precision_score, recall,
                f1_score, roc_auc, pr_auc, training_duration, model_path, schema_name,
            ),
        )
        conn.commit()
        return cur.lastrowid, next_version
    finally:
        conn.close()


def activate_model_version(model_name: str, version: int, db_path: DbPath = None) -> Optional[dict]:
    """Mark exactly one version of `model_name` as active (is_active=1),
    clearing the flag on any other version of the same model_name. Returns
    the newly-active training run row, or None if that version doesn't
    exist (nothing is changed in that case)."""
    conn = get_connection(db_path)
    try:
        row = conn.execute(
            "SELECT * FROM model_training_runs WHERE model_name = ? AND version = ?",
            (model_name, version),
        ).fetchone()
        if row is None:
            return None
        conn.execute("UPDATE model_training_runs SET is_active = 0 WHERE model_name = ?", (model_name,))
        conn.execute(
            "UPDATE model_training_runs SET is_active = 1 WHERE model_name = ? AND version = ?",
            (model_name, version),
        )
        conn.commit()
        return _row_to_dict(
            conn.execute(
                "SELECT * FROM model_training_runs WHERE model_name = ? AND version = ?",
                (model_name, version),
            ).fetchone()
        )
    finally:
        conn.close()


def get_active_model_version(model_name: str, db_path: DbPath = None) -> Optional[dict]:
    conn = get_connection(db_path)
    try:
        row = conn.execute(
            "SELECT * FROM model_training_runs WHERE model_name = ? AND is_active = 1", (model_name,)
        ).fetchone()
        return _row_to_dict(row)
    finally:
        conn.close()


def list_model_versions(model_name: str, db_path: DbPath = None, live_only: bool = False) -> list[dict]:
    """All trained versions of one model_name, newest first (model
    versioning / retraining history — doc item 6). With live_only=True only
    versions trained on the live-inference 'bank_transactions' schema are
    returned — the only ones an admin may roll back to."""
    conn = get_connection(db_path)
    try:
        sql = "SELECT * FROM model_training_runs WHERE model_name = ?"
        params: list = [model_name]
        if live_only:
            sql += " AND schema_name = 'bank_transactions'"
        rows = conn.execute(sql + " ORDER BY version DESC", params).fetchall()
        return _rows_to_dicts(rows)
    finally:
        conn.close()


def list_latest_runs_per_dataset(db_path: DbPath = None) -> list[dict]:
    """The most recent training run for every (model, dataset) pair — what
    the Model Evaluation screen compares side by side, so results from the
    demo dataset and from each public dataset never get mixed together."""
    conn = get_connection(db_path)
    try:
        rows = conn.execute(
            """
            SELECT r.* FROM model_training_runs r
            JOIN (
                SELECT model_name, dataset_name, MAX(training_id) AS max_id
                FROM model_training_runs GROUP BY model_name, dataset_name
            ) latest ON latest.max_id = r.training_id
            ORDER BY r.dataset_name, r.model_name
            """
        ).fetchall()
        return _rows_to_dicts(rows)
    finally:
        conn.close()


def get_latest_training_run(model_name: str, db_path: DbPath = None) -> Optional[dict]:
    conn = get_connection(db_path)
    try:
        row = conn.execute(
            """
            SELECT * FROM model_training_runs WHERE model_name = ?
            ORDER BY training_date DESC LIMIT 1
            """,
            (model_name,),
        ).fetchone()
        return _row_to_dict(row)
    finally:
        conn.close()


def list_training_runs(db_path: DbPath = None) -> list[dict]:
    conn = get_connection(db_path)
    try:
        rows = conn.execute(
            "SELECT * FROM model_training_runs ORDER BY training_date DESC"
        ).fetchall()
        return _rows_to_dicts(rows)
    finally:
        conn.close()


def get_best_model_by_f1(db_path: DbPath = None) -> Optional[dict]:
    """Latest run per model, ranked by F1 — used to default the active model
    (Section 20A) the first time Settings/Model Training needs a suggestion."""
    conn = get_connection(db_path)
    try:
        row = conn.execute(
            """
            SELECT t1.* FROM model_training_runs t1
            INNER JOIN (
                SELECT model_name, MAX(training_date) AS latest
                FROM model_training_runs GROUP BY model_name
            ) t2 ON t1.model_name = t2.model_name AND t1.training_date = t2.latest
            ORDER BY t1.f1_score DESC LIMIT 1
            """
        ).fetchone()
        return _row_to_dict(row)
    finally:
        conn.close()


# ---------------------------------------------------------------------------
# app_settings
# ---------------------------------------------------------------------------

def get_setting(key: str, default: Optional[str] = None, db_path: DbPath = None) -> Optional[str]:
    conn = get_connection(db_path)
    try:
        row = conn.execute(
            "SELECT setting_value FROM app_settings WHERE setting_key = ?", (key,)
        ).fetchone()
        return row["setting_value"] if row else default
    finally:
        conn.close()


def set_setting(key: str, value: str, db_path: DbPath = None) -> None:
    conn = get_connection(db_path)
    try:
        conn.execute(
            """
            INSERT INTO app_settings (setting_key, setting_value, updated_at)
            VALUES (?, ?, ?)
            ON CONFLICT(setting_key) DO UPDATE SET
                setting_value = excluded.setting_value,
                updated_at = excluded.updated_at
            """,
            (key, value, _now()),
        )
        conn.commit()
    finally:
        conn.close()


def get_all_settings(db_path: DbPath = None) -> dict[str, str]:
    conn = get_connection(db_path)
    try:
        rows = conn.execute("SELECT setting_key, setting_value FROM app_settings").fetchall()
        return {r["setting_key"]: r["setting_value"] for r in rows}
    finally:
        conn.close()


# ---------------------------------------------------------------------------
# audit_logs (Section 12) — a lightweight, append-only trail of admin and
# customer actions. Never edited or deleted through the app; only queried.
# ---------------------------------------------------------------------------

def add_audit_log(
    username: str,
    action: str,
    entity_type: Optional[str] = None,
    entity_id: Optional[str] = None,
    details: Optional[str] = None,
    old_value: Optional[str] = None,
    new_value: Optional[str] = None,
    db_path: DbPath = None,
) -> int:
    conn = get_connection(db_path)
    try:
        cur = conn.execute(
            """
            INSERT INTO audit_logs (username, action, entity_type, entity_id, old_value, new_value, details, timestamp)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (username, action, entity_type, entity_id, old_value, new_value, details, _now()),
        )
        conn.commit()
        return cur.lastrowid
    finally:
        conn.close()


def list_audit_logs(
    username: Optional[str] = None,
    action: Optional[str] = None,
    limit: int = 200,
    db_path: DbPath = None,
) -> list[dict]:
    conn = get_connection(db_path)
    try:
        clauses, params = [], []
        if username:
            clauses.append("username = ?")
            params.append(username)
        if action:
            clauses.append("action = ?")
            params.append(action)
        query = "SELECT * FROM audit_logs"
        if clauses:
            query += " WHERE " + " AND ".join(clauses)
        query += " ORDER BY timestamp DESC LIMIT ?"
        params.append(limit)
        rows = conn.execute(query, params).fetchall()
        return _rows_to_dicts(rows)
    finally:
        conn.close()


def list_all_rule_scores(db_path: DbPath = None) -> list[float]:
    """All historical rule_score values (falling back to fraud_probability
    for older rows saved before rule_score existed) -- feeds the Settings
    screen's threshold-impact preview (doc item 10): "if I move this
    threshold, how many of our actual past transactions would move
    buckets?" rather than a purely abstract description."""
    conn = get_connection(db_path)
    try:
        rows = conn.execute(
            "SELECT COALESCE(rule_score, fraud_probability) AS score FROM fraud_predictions"
        ).fetchall()
        return [r["score"] for r in rows]
    finally:
        conn.close()


# ---------------------------------------------------------------------------
# Dashboard aggregates (Section 29 — Bank Dashboard KPI cards / charts).
# Every number here is computed live from the current tables, never
# hard-coded (Section 42).
# ---------------------------------------------------------------------------

def count_customers(status: Optional[str] = None, db_path: DbPath = None) -> int:
    conn = get_connection(db_path)
    try:
        if status:
            return conn.execute(
                "SELECT COUNT(*) FROM customers WHERE status = ?", (status,)
            ).fetchone()[0]
        return conn.execute("SELECT COUNT(*) FROM customers").fetchone()[0]
    finally:
        conn.close()


def count_high_risk_transactions(db_path: DbPath = None) -> int:
    """Transactions whose most recent prediction is HIGH or CRITICAL."""
    conn = get_connection(db_path)
    try:
        row = conn.execute(
            """
            SELECT COUNT(*) FROM (
                SELECT t.transaction_id,
                       (SELECT fp.risk_level FROM fraud_predictions fp
                         WHERE fp.transaction_id = t.transaction_id
                         ORDER BY fp.predicted_at DESC LIMIT 1) AS risk_level
                FROM transactions t
            ) WHERE risk_level IN ('HIGH', 'CRITICAL')
            """
        ).fetchone()
        return row[0]
    finally:
        conn.close()


def count_fraud_detected_transactions(db_path: DbPath = None) -> int:
    """Transactions whose most recent prediction flagged them as fraud (prediction = 1)."""
    conn = get_connection(db_path)
    try:
        row = conn.execute(
            """
            SELECT COUNT(*) FROM (
                SELECT t.transaction_id,
                       (SELECT fp.prediction FROM fraud_predictions fp
                         WHERE fp.transaction_id = t.transaction_id
                         ORDER BY fp.predicted_at DESC LIMIT 1) AS prediction
                FROM transactions t
            ) WHERE prediction = 1
            """
        ).fetchone()
        return row[0]
    finally:
        conn.close()


def count_pending_cases(db_path: DbPath = None) -> int:
    """Fraud cases not yet closed (Pending or Under Review)."""
    conn = get_connection(db_path)
    try:
        row = conn.execute(
            "SELECT COUNT(*) FROM fraud_cases WHERE status IN ('Pending', 'Under Review')"
        ).fetchone()
        return row[0]
    finally:
        conn.close()


def fraud_rate(db_path: DbPath = None) -> float:
    """Fraction of all transactions flagged as fraud, in [0, 1]. 0.0 when
    there are no transactions yet (never divides by zero)."""
    total = count_transactions(db_path=db_path)
    if total == 0:
        return 0.0
    return count_fraud_detected_transactions(db_path=db_path) / total


def risk_level_distribution(db_path: DbPath = None) -> dict[str, int]:
    """Count of transactions per risk level (most recent prediction each),
    always returning all four keys so a chart never has a missing bar."""
    conn = get_connection(db_path)
    try:
        rows = conn.execute(
            """
            SELECT risk_level, COUNT(*) AS cnt FROM (
                SELECT t.transaction_id,
                       (SELECT fp.risk_level FROM fraud_predictions fp
                         WHERE fp.transaction_id = t.transaction_id
                         ORDER BY fp.predicted_at DESC LIMIT 1) AS risk_level
                FROM transactions t
            )
            WHERE risk_level IS NOT NULL
            GROUP BY risk_level
            """
        ).fetchall()
        counts = {"LOW": 0, "MEDIUM": 0, "HIGH": 0, "CRITICAL": 0}
        for r in rows:
            counts[r["risk_level"]] = r["cnt"]
        return counts
    finally:
        conn.close()


def transactions_per_day(days: int = 14, db_path: DbPath = None) -> list[dict]:
    """Transaction volume per calendar day for the last `days` days
    (Section 29 "Transaction Volume" chart), oldest first. Days with zero
    transactions are included with count 0 so the chart's x-axis is
    continuous rather than skipping gaps."""
    conn = get_connection(db_path)
    try:
        rows = conn.execute(
            """
            SELECT substr(transaction_time, 1, 10) AS day, COUNT(*) AS cnt
            FROM transactions
            WHERE date(transaction_time) >= date('now', ?)
            GROUP BY day
            ORDER BY day
            """,
            (f"-{days - 1} days",),
        ).fetchall()
        by_day = {r["day"]: r["cnt"] for r in rows}
        from datetime import datetime, timedelta

        today = datetime.now().date()
        result = []
        for offset in range(days - 1, -1, -1):
            d = (today - timedelta(days=offset)).isoformat()
            result.append({"day": d, "count": by_day.get(d, 0)})
        return result
    finally:
        conn.close()


def fraud_by_transaction_type(db_path: DbPath = None) -> dict[str, int]:
    """Count of fraud-flagged (prediction=1) transactions grouped by
    transaction_type (Section 29 "Fraud by Transaction Type" chart)."""
    conn = get_connection(db_path)
    try:
        rows = conn.execute(
            """
            SELECT t.transaction_type AS ttype, COUNT(*) AS cnt
            FROM transactions t
            WHERE (
                SELECT fp.prediction FROM fraud_predictions fp
                 WHERE fp.transaction_id = t.transaction_id
                 ORDER BY fp.predicted_at DESC LIMIT 1
            ) = 1
            GROUP BY t.transaction_type
            ORDER BY cnt DESC
            """
        ).fetchall()
        return {r["ttype"]: r["cnt"] for r in rows}
    finally:
        conn.close()


def customer_account_summary(customer_id: str, db_path: DbPath = None) -> dict:
    """Section 7 customer dashboard KPIs: total transactions, total
    spending, and suspicious-transaction count for ONE customer."""
    conn = get_connection(db_path)
    try:
        row = conn.execute(
            """
            SELECT
                COUNT(*) AS total_transactions,
                COALESCE(SUM(amount), 0) AS total_spending,
                SUM(CASE WHEN (
                    SELECT fp.risk_level FROM fraud_predictions fp
                     WHERE fp.transaction_id = t.transaction_id
                     ORDER BY fp.predicted_at DESC LIMIT 1
                ) IN ('HIGH', 'CRITICAL') THEN 1 ELSE 0 END) AS suspicious_transactions
            FROM transactions t
            WHERE t.customer_id = ?
            """,
            (customer_id,),
        ).fetchone()
        return dict(row)
    finally:
        conn.close()
