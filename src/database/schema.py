"""
src/database/schema.py

Defines and creates all 10 SQLite tables (Section 10):
users, customers, cards, transactions, fraud_predictions, fraud_cases,
fraud_case_notes, model_training_runs, app_settings, audit_logs.

initialize_schema() is idempotent (CREATE TABLE IF NOT EXISTS) so it is safe
to call on every app startup, and safe for tests to call against a fresh
temp/in-memory database.

Schema migration
----------------
`CREATE TABLE IF NOT EXISTS` never touches a table that already exists, so a
database file created by an OLDER version of the app would silently keep its
old columns and then crash (or quietly misbehave) when newer code reads/writes
columns that were added later. To prevent that, initialize_schema() also:

  1. builds the current schema in a throw-away in-memory database and uses it
     as the reference for what every table SHOULD look like;
  2. compares that against the real database and `ALTER TABLE ... ADD COLUMN`s
     anything that is missing (existing rows are preserved, and NOT NULL /
     DEFAULT rules are respected — see _add_missing_columns);
  3. records SCHEMA_VERSION in `PRAGMA user_version` so future, non-additive
     migrations (renames, type changes) have a reliable starting point.

Additive changes are handled automatically. Anything that cannot be done
safely with ALTER TABLE (renaming/removing a column, changing a type) needs an
explicit entry in _MIGRATIONS below.
"""

from __future__ import annotations

import logging
import sqlite3
from datetime import datetime, timezone
from pathlib import Path
from typing import Optional

from config.settings import (
    DEFAULT_ACTIVE_MODEL,
    DEFAULT_LOG_LEVEL,
    DEFAULT_RISK_THRESHOLDS,
    DEFAULT_SIMULATION_INTERVAL_SECONDS,
)
from src.database.connection import get_connection

# ---------------------------------------------------------------------------
# DDL
# ---------------------------------------------------------------------------

_SCHEMA_SQL = """
CREATE TABLE IF NOT EXISTS users (
    id                      INTEGER PRIMARY KEY AUTOINCREMENT,
    username                TEXT NOT NULL UNIQUE,
    password_hash           TEXT NOT NULL,
    role                    TEXT NOT NULL CHECK (role IN ('admin', 'customer')),
    customer_id             TEXT,                       -- NULL for admin users
    status                  TEXT NOT NULL DEFAULT 'active' CHECK (status IN ('active', 'inactive')),
    failed_login_attempts   INTEGER NOT NULL DEFAULT 0,  -- Section 11: reset to 0 on any successful login
    locked_until            TEXT,                        -- NULL unless locked out after repeated failures
    must_change_password    INTEGER NOT NULL DEFAULT 0,  -- 1 forces a password change before anything else
    last_login              TEXT,
    created_at              TEXT NOT NULL DEFAULT (datetime('now')),
    FOREIGN KEY (customer_id) REFERENCES customers (customer_id) ON DELETE SET NULL
);

CREATE TABLE IF NOT EXISTS customers (
    customer_id             TEXT PRIMARY KEY,
    full_name               TEXT NOT NULL,
    email                   TEXT,
    phone                   TEXT,
    address                 TEXT,
    account_number_masked   TEXT,
    status                  TEXT NOT NULL DEFAULT 'active' CHECK (status IN ('active', 'inactive')),
    created_at              TEXT NOT NULL DEFAULT (datetime('now'))
);

CREATE TABLE IF NOT EXISTS cards (
    card_id             TEXT PRIMARY KEY,
    customer_id         TEXT NOT NULL,
    last_four_digits    TEXT NOT NULL,
    card_type           TEXT NOT NULL,
    issue_date          TEXT,
    expiry_date         TEXT,
    status              TEXT NOT NULL DEFAULT 'active'
                        CHECK (status IN ('active', 'suspicious', 'blocked', 'under_investigation', 'expired')),
    FOREIGN KEY (customer_id) REFERENCES customers (customer_id) ON DELETE CASCADE
);

CREATE TABLE IF NOT EXISTS transactions (
    transaction_id      TEXT PRIMARY KEY,
    customer_id         TEXT NOT NULL,
    card_id             TEXT NOT NULL,
    amount               REAL NOT NULL,
    transaction_time    TEXT NOT NULL,           -- real/simulated wall-clock time (Section 22B)
    source_time         TEXT,                    -- original CSV timestamp, if replayed from sample data
    merchant             TEXT,
    merchant_category    TEXT,
    location              TEXT,
    transaction_type     TEXT,
    device                TEXT,
    ip_address             TEXT,                 -- doc item 3: simple network-risk signals, no external API
    country                 TEXT,                 -- country the IP/transaction claims to originate from
    network_type             TEXT,                -- e.g. 'Home Network','Mobile Data','Public WiFi','VPN','Proxy'
    status                TEXT NOT NULL DEFAULT 'PENDING'
                          CHECK (status IN ('PENDING', 'APPROVED', 'REVIEW', 'ALERT', 'DECLINED', 'CUSTOMER_REPORTED')),
    created_at            TEXT NOT NULL DEFAULT (datetime('now')),
    FOREIGN KEY (customer_id) REFERENCES customers (customer_id) ON DELETE CASCADE,
    FOREIGN KEY (card_id) REFERENCES cards (card_id) ON DELETE CASCADE
);

CREATE TABLE IF NOT EXISTS fraud_predictions (
    prediction_id       INTEGER PRIMARY KEY AUTOINCREMENT,
    transaction_id       TEXT NOT NULL,
    model_name            TEXT NOT NULL,
    prediction             INTEGER NOT NULL CHECK (prediction IN (0, 1)),
    fraud_probability      REAL NOT NULL,        -- the model's own score, stored UNCHANGED (Section 26A)
    rule_score              REAL,                -- fraud_probability + capped rule-based adjustment; drives risk_level
    reasons                  TEXT,                -- JSON list of plain-English explanation strings (Section 26A)
    risk_level                TEXT NOT NULL CHECK (risk_level IN ('LOW', 'MEDIUM', 'HIGH', 'CRITICAL')),
    predicted_at                TEXT NOT NULL DEFAULT (datetime('now')),
    FOREIGN KEY (transaction_id) REFERENCES transactions (transaction_id) ON DELETE CASCADE
);

CREATE TABLE IF NOT EXISTS fraud_cases (
    case_id              INTEGER PRIMARY KEY AUTOINCREMENT,
    transaction_id        TEXT NOT NULL,
    customer_id            TEXT NOT NULL,
    fraud_probability      REAL NOT NULL,
    risk_level              TEXT NOT NULL CHECK (risk_level IN ('LOW', 'MEDIUM', 'HIGH', 'CRITICAL')),
    status                  TEXT NOT NULL DEFAULT 'Pending'
                            CHECK (status IN ('Pending', 'Under Review', 'Confirmed Fraud', 'False Positive', 'Resolved')),
    source                   TEXT NOT NULL DEFAULT 'ML_DETECTED'
                            CHECK (source IN ('ML_DETECTED', 'CUSTOMER_REPORTED')),
    reasons                  TEXT,                -- JSON list of explanation strings, copied from fraud_predictions
    model_prediction          INTEGER CHECK (model_prediction IN (0, 1) OR model_prediction IS NULL),
                                                    -- the model's prediction at the time this case was opened
                                                    -- (NULL for a customer report with no prior ML alert)
    actual_outcome             TEXT CHECK (actual_outcome IN ('FRAUD', 'LEGITIMATE') OR actual_outcome IS NULL),
                                                    -- set once an investigator resolves the case, so
                                                    -- model_prediction vs actual_outcome can be compared later
                                                    -- as a feedback/evaluation loop (Section 18/19)
    investigator_notes      TEXT,                -- short current-status summary; full audit trail is fraud_case_notes
    created_at              TEXT NOT NULL DEFAULT (datetime('now')),
    updated_at              TEXT NOT NULL DEFAULT (datetime('now')),
    FOREIGN KEY (transaction_id) REFERENCES transactions (transaction_id) ON DELETE CASCADE,
    FOREIGN KEY (customer_id) REFERENCES customers (customer_id) ON DELETE CASCADE
);

CREATE TABLE IF NOT EXISTS fraud_case_notes (
    note_id                  INTEGER PRIMARY KEY AUTOINCREMENT,
    case_id                    INTEGER NOT NULL,
    investigator_username      TEXT NOT NULL,
    note_text                  TEXT NOT NULL,
    created_at                  TEXT NOT NULL DEFAULT (datetime('now')),
    FOREIGN KEY (case_id) REFERENCES fraud_cases (case_id) ON DELETE CASCADE
);

CREATE TABLE IF NOT EXISTS model_training_runs (
    training_id           INTEGER PRIMARY KEY AUTOINCREMENT,
    model_name              TEXT NOT NULL,
    version                   INTEGER NOT NULL DEFAULT 1,  -- auto-incremented per model_name (model versioning)
    dataset_name             TEXT NOT NULL,
    training_date             TEXT NOT NULL DEFAULT (datetime('now')),
    accuracy                  REAL,
    precision_score            REAL,
    recall                      REAL,
    f1_score                     REAL,
    roc_auc                       REAL,
    pr_auc                         REAL,
    training_duration               REAL,        -- seconds
    model_path                       TEXT,
    is_active                         INTEGER NOT NULL DEFAULT 0, -- 1 for the version currently serving live predictions
    schema_name                       TEXT NOT NULL DEFAULT 'bank_transactions'
                                                     -- which dataset schema it was trained on; only
                                                     -- 'bank_transactions' models can serve live predictions (Section 41)
);

CREATE TABLE IF NOT EXISTS app_settings (
    setting_key       TEXT PRIMARY KEY,
    setting_value      TEXT NOT NULL,
    updated_at          TEXT NOT NULL DEFAULT (datetime('now'))
);

CREATE TABLE IF NOT EXISTS audit_logs (
    audit_id       INTEGER PRIMARY KEY AUTOINCREMENT,
    username         TEXT NOT NULL,      -- who performed the action ('system' for automated actions)
    action             TEXT NOT NULL,      -- short verb phrase, e.g. 'CHANGE_RISK_THRESHOLD'
    entity_type          TEXT,              -- e.g. 'customer', 'card', 'fraud_case', 'app_settings'
    entity_id              TEXT,              -- id of the affected row, if any
    old_value                TEXT,              -- e.g. 'UNDER_REVIEW' -- NULL when not applicable
    new_value                  TEXT,              -- e.g. 'CONFIRMED_FRAUD'
    details                  TEXT,              -- free-text human-readable detail
    timestamp                 TEXT NOT NULL DEFAULT (datetime('now'))
);

CREATE INDEX IF NOT EXISTS idx_transactions_customer ON transactions (customer_id);
CREATE INDEX IF NOT EXISTS idx_transactions_card ON transactions (card_id);
CREATE INDEX IF NOT EXISTS idx_transactions_time ON transactions (transaction_time);
CREATE INDEX IF NOT EXISTS idx_predictions_transaction ON fraud_predictions (transaction_id);
CREATE INDEX IF NOT EXISTS idx_cases_status ON fraud_cases (status);
CREATE INDEX IF NOT EXISTS idx_cases_customer ON fraud_cases (customer_id);
CREATE INDEX IF NOT EXISTS idx_case_notes_case ON fraud_case_notes (case_id);
CREATE INDEX IF NOT EXISTS idx_audit_logs_timestamp ON audit_logs (timestamp);
CREATE INDEX IF NOT EXISTS idx_audit_logs_username ON audit_logs (username);
"""

# Note: "precision" is a valid SQLite column name but reserved-ish in some
# tooling/ORMs, so model_training_runs uses precision_score for clarity —
# it is still surfaced to the UI/report layer as "Precision".

# ---------------------------------------------------------------------------
# Default app_settings seed values (Section 33A) — only inserted if missing,
# so re-running initialize_schema() never clobbers admin-changed settings.
# ---------------------------------------------------------------------------

_DEFAULT_SETTINGS = {
    "risk_threshold_low_max": str(DEFAULT_RISK_THRESHOLDS["low_max"]),
    "risk_threshold_medium_max": str(DEFAULT_RISK_THRESHOLDS["medium_max"]),
    "risk_threshold_high_max": str(DEFAULT_RISK_THRESHOLDS["high_max"]),
    "active_model": DEFAULT_ACTIVE_MODEL,
    "simulation_interval_seconds": str(DEFAULT_SIMULATION_INTERVAL_SECONDS),
    "logging_level": DEFAULT_LOG_LEVEL,
}


# ---------------------------------------------------------------------------
# Schema versioning / migration
# ---------------------------------------------------------------------------

# Bump this whenever the schema changes in a way that needs a migration step
# (or simply to record that the layout moved on).
#   1 = unknown / pre-versioning database
#   2 = first version that tracks PRAGMA user_version
#   3 = model_training_runs.schema_name added (+ back-filled from dataset_name)
SCHEMA_VERSION = 3


def _migrate_to_3(conn: sqlite3.Connection) -> None:
    """The column itself is added by _add_missing_columns() (default
    'bank_transactions'); this step corrects OLD rows that were trained on a
    public evaluation dataset, which the default would mislabel."""
    conn.execute(
        "UPDATE model_training_runs SET schema_name = 'creditcard' "
        "WHERE lower(dataset_name) LIKE 'creditcard%'"
    )
    conn.execute(
        "UPDATE model_training_runs SET schema_name = 'engineered_transactions' "
        "WHERE lower(dataset_name) LIKE '%fraud_detection_100000%' OR lower(dataset_name) LIKE 'engineered%'"
    )


# Explicit, ordered migration steps for changes ALTER TABLE ADD COLUMN cannot
# express (here: data back-fills). Key = the schema version the step upgrades
# TO; value = a function taking an open sqlite3.Connection. Structural
# additive changes are covered automatically by _add_missing_columns().
_MIGRATIONS: dict = {3: _migrate_to_3}

_logger = logging.getLogger("fraud_detection_app")


def _table_names(conn: sqlite3.Connection) -> list[str]:
    rows = conn.execute(
        "SELECT name FROM sqlite_master WHERE type = 'table' AND name NOT LIKE 'sqlite_%'"
    ).fetchall()
    return [r[0] for r in rows]


def _table_info(conn: sqlite3.Connection, table: str) -> list[sqlite3.Row]:
    return conn.execute(f'PRAGMA table_info("{table}")').fetchall()


def _add_missing_columns(conn: sqlite3.Connection) -> list[tuple[str, str]]:
    """Add every column that exists in the CURRENT schema but not in `conn`'s
    existing tables. Returns [(table, column), ...] for what was added.

    SQLite's ALTER TABLE ADD COLUMN has restrictions, handled here:
      * a NOT NULL column needs a constant, non-NULL DEFAULT -> kept as-is
        when the reference column has one;
      * a NOT NULL column with no default can't be added to a table that
        already has rows -> added as nullable instead (the app code always
        supplies a value on insert);
      * a DEFAULT that is an *expression* such as (datetime('now')) is not
        allowed -> the column is added without it and existing rows are
        back-filled with that expression afterwards;
      * PRIMARY KEY / UNIQUE columns can't be added at all (never needed so far).
    CHECK and FOREIGN KEY clauses are not recoverable from PRAGMA table_info,
    so a column added by migration doesn't carry them; the application layer
    already validates those values.
    """
    reference = sqlite3.connect(":memory:")
    try:
        reference.row_factory = sqlite3.Row
        reference.executescript(_SCHEMA_SQL)

        added: list[tuple[str, str]] = []
        existing_tables = set(_table_names(conn))
        for table in _table_names(reference):
            if table not in existing_tables:
                continue  # whole table missing -> CREATE TABLE IF NOT EXISTS makes it
            have = {row["name"] for row in _table_info(conn, table)}
            for col in _table_info(reference, table):
                if col["name"] in have:
                    continue
                name, ctype = col["name"], col["type"] or ""
                default = col["dflt_value"]
                is_expression_default = default is not None and default.strip().startswith("(")

                ddl = f'ALTER TABLE "{table}" ADD COLUMN "{name}" {ctype}'.rstrip()
                if default is not None and not is_expression_default:
                    ddl += f" DEFAULT {default}"
                    if col["notnull"]:
                        ddl += " NOT NULL"
                conn.execute(ddl)
                if is_expression_default:
                    conn.execute(f'UPDATE "{table}" SET "{name}" = {default} WHERE "{name}" IS NULL')
                added.append((table, name))
                _logger.warning(
                    "Database migration: added missing column %s.%s (%s).", table, name, ctype or "untyped"
                )
        return added
    finally:
        reference.close()


def _run_migrations(conn: sqlite3.Connection) -> None:
    current = conn.execute("PRAGMA user_version").fetchone()[0]
    if current > SCHEMA_VERSION:
        _logger.warning(
            "Database schema version (%s) is newer than this application supports (%s). "
            "It will be used as-is, but consider updating the application.",
            current, SCHEMA_VERSION,
        )
        return

    for target_version in sorted(v for v in _MIGRATIONS if current < v <= SCHEMA_VERSION):
        _logger.info("Applying database migration to schema version %s.", target_version)
        _MIGRATIONS[target_version](conn)

    if current != SCHEMA_VERSION:
        conn.execute(f"PRAGMA user_version = {int(SCHEMA_VERSION)}")


def get_schema_version(db_path: Optional[Path | str] = None) -> int:
    """The `PRAGMA user_version` stored in the database (0 if never set)."""
    conn = get_connection(db_path)
    try:
        return conn.execute("PRAGMA user_version").fetchone()[0]
    finally:
        conn.close()


def initialize_schema(db_path: Optional[Path | str] = None) -> None:
    """Create all tables (if not already present) and seed default settings.

    Safe to call every app startup and from test fixtures against a temp DB.
    """
    conn: sqlite3.Connection = get_connection(db_path)
    try:
        # Bring any pre-existing tables up to the current layout BEFORE the
        # main script runs, so indexes/statements that reference newer
        # columns can never fail against an old database file.
        _add_missing_columns(conn)
        conn.executescript(_SCHEMA_SQL)
        _run_migrations(conn)

        now = datetime.now(timezone.utc).isoformat(timespec="seconds")
        for key, value in _DEFAULT_SETTINGS.items():
            conn.execute(
                """
                INSERT INTO app_settings (setting_key, setting_value, updated_at)
                VALUES (?, ?, ?)
                ON CONFLICT(setting_key) DO NOTHING
                """,
                (key, value, now),
            )
        conn.commit()
    finally:
        conn.close()
