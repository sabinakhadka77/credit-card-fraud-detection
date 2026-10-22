"""
src/database/connection.py

SQLite connection handling for the Credit Card Fraud Detection System.

Design notes (see Section 22A for why this matters):
- SQLite connections are NOT thread-safe by default. Rather than sharing one
  global connection across the GUI thread and the simulator worker thread,
  every call to get_connection() opens a fresh connection. This is cheap for
  SQLite and means each thread (main GUI thread, QThread worker, pytest) gets
  its own connection scoped to its own lifetime — the pattern the simulator
  worker (Phase 8) and tests (Phase 2) both rely on.
- Foreign keys are OFF by default in SQLite and must be enabled per-connection.
- row_factory = sqlite3.Row so callers can access columns by name (row["amount"])
  as well as by index, which keeps crud.py and the UI layer readable.
"""

from __future__ import annotations

import sqlite3
from contextlib import contextmanager
from pathlib import Path
from typing import Iterator, Optional

from config.settings import DATABASE_PATH


def get_connection(db_path: Optional[Path | str] = None) -> sqlite3.Connection:
    """Open a new SQLite connection with foreign keys enabled and Row access.

    Args:
        db_path: Override path (e.g. ":memory:" or a pytest tmp_path db for
            tests, per Section 38 — tests must never touch the real
            database/fraud_detection.db). Defaults to the real app database.
    """
    target = str(db_path) if db_path is not None else str(DATABASE_PATH)
    conn = sqlite3.connect(target)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA foreign_keys = ON;")
    return conn


@contextmanager
def db_session(db_path: Optional[Path | str] = None) -> Iterator[sqlite3.Connection]:
    """Context manager: open a connection, commit on success, rollback on
    error, always close. Preferred way to run a unit of work.

        with db_session() as conn:
            conn.execute("INSERT INTO customers (...) VALUES (...)", (...))
    """
    conn = get_connection(db_path)
    try:
        yield conn
        conn.commit()
    except Exception:
        conn.rollback()
        raise
    finally:
        conn.close()
