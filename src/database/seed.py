"""
src/database/seed.py

Section 9/21: the app needs at least one working login on a totally fresh
database. scripts/generate_demo_data.py (Phase 3) seeds customers/cards/
transactions but deliberately does not create `users` rows — login
accounts are a separate concern from demo banking data. This module
creates exactly one default administrator account, idempotently, so
`python main.py` is usable immediately after `initialize_schema()` without
a separate manual setup step.

Demo credentials (documented in README.md, Section 21):
    username: admin
    password: Admin@123

This is an ACADEMIC PROTOTYPE default password (Section 35's disclaimer
applies) — real deployments would never ship a hard-coded default
credential like this.
"""

from __future__ import annotations

from src.database import crud
from src.utils.logging_setup import get_logger
from src.utils.security import hash_password

logger = get_logger()

DEFAULT_ADMIN_USERNAME = "admin"
DEFAULT_ADMIN_PASSWORD = "Admin@123"  # noqa: S105 - documented academic demo credential, not a secret


def ensure_default_admin(db_path=None) -> None:
    """Create the default admin account only if no admin account exists
    yet. Safe to call on every app startup (Section 33A pattern)."""
    existing = crud.get_user_by_username(DEFAULT_ADMIN_USERNAME, db_path=db_path)
    if existing is not None:
        return

    crud.create_user(
        username=DEFAULT_ADMIN_USERNAME,
        password_hash=hash_password(DEFAULT_ADMIN_PASSWORD),
        role="admin",
        must_change_password=True,  # doc item 10: forced change on first login, not just documented
        db_path=db_path,
    )
    logger.info("Created default admin account '%s' (first run, must change password).", DEFAULT_ADMIN_USERNAME)
