"""
tests/test_schema_migration.py

An older database file (created before columns such as
users.must_change_password or transactions.ip_address existed) must be
upgraded in place by initialize_schema() — existing rows preserved, new
columns present with sensible defaults — instead of crashing the app the
first time newer code touches a missing column.
"""

import sqlite3

import pytest

from src.database import crud
from src.database.schema import SCHEMA_VERSION, get_schema_version, initialize_schema

pytestmark = pytest.mark.database

# A deliberately OLD layout: no lockout columns, no must_change_password,
# no last_login on users; no network columns on transactions; no
# rule_score/reasons on fraud_predictions; no version/is_active on training runs.
_OLD_SCHEMA = """
CREATE TABLE users (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    username TEXT NOT NULL UNIQUE,
    password_hash TEXT NOT NULL,
    role TEXT NOT NULL,
    customer_id TEXT,
    status TEXT NOT NULL DEFAULT 'active',
    created_at TEXT NOT NULL DEFAULT (datetime('now'))
);
CREATE TABLE customers (
    customer_id TEXT PRIMARY KEY, full_name TEXT NOT NULL, email TEXT, phone TEXT,
    address TEXT, account_number_masked TEXT, status TEXT NOT NULL DEFAULT 'active',
    created_at TEXT NOT NULL DEFAULT (datetime('now'))
);
CREATE TABLE cards (
    card_id TEXT PRIMARY KEY, customer_id TEXT NOT NULL, last_four_digits TEXT NOT NULL,
    card_type TEXT NOT NULL, issue_date TEXT, expiry_date TEXT, status TEXT NOT NULL DEFAULT 'active'
);
CREATE TABLE transactions (
    transaction_id TEXT PRIMARY KEY, customer_id TEXT NOT NULL, card_id TEXT NOT NULL,
    amount REAL NOT NULL, transaction_time TEXT NOT NULL, merchant TEXT, merchant_category TEXT,
    location TEXT, transaction_type TEXT, device TEXT, status TEXT NOT NULL DEFAULT 'PENDING',
    created_at TEXT NOT NULL DEFAULT (datetime('now'))
);
CREATE TABLE fraud_predictions (
    prediction_id INTEGER PRIMARY KEY AUTOINCREMENT, transaction_id TEXT NOT NULL,
    model_name TEXT NOT NULL, prediction INTEGER NOT NULL, fraud_probability REAL NOT NULL,
    risk_level TEXT NOT NULL, predicted_at TEXT NOT NULL DEFAULT (datetime('now'))
);
CREATE TABLE model_training_runs (
    training_id INTEGER PRIMARY KEY AUTOINCREMENT, model_name TEXT NOT NULL, dataset_name TEXT NOT NULL,
    training_date TEXT NOT NULL DEFAULT (datetime('now')), accuracy REAL, precision_score REAL,
    recall REAL, f1_score REAL, roc_auc REAL, pr_auc REAL, training_duration REAL, model_path TEXT
);
"""


def _columns(db_path, table):
    conn = sqlite3.connect(db_path)
    try:
        return {r[1] for r in conn.execute(f"PRAGMA table_info({table})")}
    finally:
        conn.close()


@pytest.fixture
def old_db(tmp_path):
    path = tmp_path / "old.db"
    conn = sqlite3.connect(path)
    conn.executescript(_OLD_SCHEMA)
    conn.execute(
        "INSERT INTO users (username, password_hash, role) VALUES ('legacy_admin', 'pbkdf2_sha256$1$aa$bb', 'admin')"
    )
    conn.execute("INSERT INTO customers (customer_id, full_name) VALUES ('C1', 'Legacy Customer')")
    conn.execute("INSERT INTO cards (card_id, customer_id, last_four_digits, card_type) VALUES ('K1','C1','1234','Visa')")
    conn.execute(
        "INSERT INTO transactions (transaction_id, customer_id, card_id, amount, transaction_time) "
        "VALUES ('T1','C1','K1',500.0,'2026-01-01 10:00:00')"
    )
    conn.execute(
        "INSERT INTO model_training_runs (model_name, dataset_name) VALUES ('random_forest', 'old.csv')"
    )
    conn.commit()
    conn.close()
    return str(path)


class TestMigration:
    def test_old_database_is_upgraded_in_place(self, old_db):
        assert "must_change_password" not in _columns(old_db, "users")  # precondition

        initialize_schema(old_db)

        assert {"failed_login_attempts", "locked_until", "must_change_password", "last_login"} <= _columns(old_db, "users")
        assert {"ip_address", "country", "network_type", "source_time"} <= _columns(old_db, "transactions")
        assert {"rule_score", "reasons"} <= _columns(old_db, "fraud_predictions")
        assert {"version", "is_active"} <= _columns(old_db, "model_training_runs")
        assert "audit_logs" in {
            r[0] for r in sqlite3.connect(old_db).execute("SELECT name FROM sqlite_master WHERE type='table'")
        }

    def test_existing_rows_are_preserved_with_defaults(self, old_db):
        initialize_schema(old_db)

        user = crud.get_user_by_username("legacy_admin", db_path=old_db)
        assert user is not None
        assert user["failed_login_attempts"] == 0
        assert user["must_change_password"] == 0
        assert user["locked_until"] is None

        txn = crud.get_transaction("T1", db_path=old_db)
        assert txn["amount"] == 500.0
        assert txn["ip_address"] is None

        run = crud.list_model_versions("random_forest", db_path=old_db)[0]
        assert run["version"] == 1 and run["is_active"] == 0

    def test_login_path_works_on_migrated_database(self, old_db):
        """The exact calls the login screen makes must not raise."""
        initialize_schema(old_db)
        crud.record_failed_login("legacy_admin", 5, 15, db_path=old_db)
        crud.record_successful_login("legacy_admin", db_path=old_db)
        assert crud.set_password("legacy_admin", "pbkdf2_sha256$1$cc$dd", db_path=old_db)

    def test_migration_is_idempotent_and_sets_version(self, old_db):
        initialize_schema(old_db)
        initialize_schema(old_db)  # second run must be a no-op, not an error
        assert get_schema_version(old_db) == SCHEMA_VERSION

    def test_fresh_database_gets_current_version(self, temp_db):
        assert get_schema_version(temp_db) == SCHEMA_VERSION

    def test_newer_database_is_left_alone(self, tmp_path):
        path = str(tmp_path / "future.db")
        initialize_schema(path)
        conn = sqlite3.connect(path)
        conn.execute(f"PRAGMA user_version = {SCHEMA_VERSION + 5}")
        conn.commit()
        conn.close()
        initialize_schema(path)  # must not raise or downgrade
        assert get_schema_version(path) == SCHEMA_VERSION + 5
