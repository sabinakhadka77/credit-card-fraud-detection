"""
src/session/session_manager.py

Section 9 — a simple in-memory session for the lifetime of one app run.
Holds the logged-in user's id, username, role, and customer_id (only set
when role == 'customer'). Every window/screen must read the CURRENT
session via `SessionManager.current()` rather than trusting a value passed
in from a form — that is what makes role-based access enforcement
(Section 9/30/31: a customer can only ever see their OWN cards/
transactions/alerts) actually hold, instead of being cosmetic.

Not thread-safe by design: it is only ever written from the GUI thread (on
login/logout) and only ever read from the GUI thread. The Offline
Simulator worker thread (Phase 8) never touches this — it works entirely
through explicit customer_id/card_id parameters passed to
fraud_detector.process_transaction(), never through the session.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from typing import Optional

from config.settings import SESSION_TIMEOUT_MINUTES


class NotAuthenticatedError(RuntimeError):
    """Raised when code asks for the current user but nobody is logged in."""


@dataclass(frozen=True)
class SessionUser:
    user_id: int
    username: str
    role: str  # 'admin' | 'customer'
    customer_id: Optional[str]  # None for admin
    display_name: str  # full name to show in the UI (never a bare id/username)

    @property
    def is_admin(self) -> bool:
        return self.role == "admin"

    @property
    def is_customer(self) -> bool:
        return self.role == "customer"


class SessionManager:
    """Process-wide session state for the current app run (Section 9).

    Also tracks idle time for Section 11's session-timeout requirement:
    `touch()` should be called on meaningful user activity (the GUI shell
    calls it on every page navigation); `is_expired()` tells the caller
    whether more than SESSION_TIMEOUT_MINUTES has passed since the last
    touch, so a forgotten, unattended session doesn't stay logged in
    indefinitely."""

    _current: Optional[SessionUser] = None
    _last_activity: Optional[datetime] = None

    @classmethod
    def login(cls, user_row: dict, display_name: Optional[str] = None) -> SessionUser:
        """Establish the session from a `users` row (as returned by
        crud.get_user_by_username), after password verification has
        already succeeded. `display_name` is the customer's full name for
        a customer login (looked up separately since it lives on the
        `customers` row, not `users`); admin display_name defaults to the
        username itself."""
        session = SessionUser(
            user_id=user_row["id"],
            username=user_row["username"],
            role=user_row["role"],
            customer_id=user_row.get("customer_id"),
            display_name=display_name or user_row["username"],
        )
        cls._current = session
        cls._last_activity = datetime.now(timezone.utc)
        return session

    @classmethod
    def logout(cls) -> None:
        cls._current = None
        cls._last_activity = None

    @classmethod
    def current(cls) -> SessionUser:
        if cls._current is None:
            raise NotAuthenticatedError("No user is currently logged in.")
        return cls._current

    @classmethod
    def is_authenticated(cls) -> bool:
        return cls._current is not None

    @classmethod
    def current_or_none(cls) -> Optional[SessionUser]:
        return cls._current

    @classmethod
    def touch(cls) -> None:
        """Record activity now, resetting the idle-timeout clock (Section 11)."""
        if cls._current is not None:
            cls._last_activity = datetime.now(timezone.utc)

    @classmethod
    def is_expired(cls, timeout_minutes: int = SESSION_TIMEOUT_MINUTES) -> bool:
        """True once more than `timeout_minutes` has passed since the last
        `touch()` -- False if nobody is logged in (nothing to expire)."""
        if cls._current is None or cls._last_activity is None:
            return False
        return datetime.now(timezone.utc) - cls._last_activity > timedelta(minutes=timeout_minutes)
