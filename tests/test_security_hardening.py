"""
tests/test_security_hardening.py

Doc item 11: failed-login lockout tracking (src/database/crud.py) and
session idle-timeout (src/session/session_manager.py).
"""

from __future__ import annotations

import time
from datetime import datetime, timedelta, timezone

import pytest

from src.database import crud
from src.session.session_manager import SessionManager

pytestmark = pytest.mark.database


@pytest.fixture
def user(temp_db):
    crud.create_user("officer1", "hashed:pw", role="admin", db_path=temp_db)
    return "officer1"


class TestFailedLoginLockout:
    def test_failed_attempts_increment(self, temp_db, user):
        u = crud.record_failed_login(user, lockout_threshold=5, lockout_minutes=15, db_path=temp_db)
        assert u["failed_login_attempts"] == 1
        assert u["locked_until"] is None

    def test_reaching_threshold_locks_account_and_resets_counter(self, temp_db, user):
        for _ in range(4):
            crud.record_failed_login(user, lockout_threshold=5, lockout_minutes=15, db_path=temp_db)
        u = crud.record_failed_login(user, lockout_threshold=5, lockout_minutes=15, db_path=temp_db)
        assert u["locked_until"] is not None
        assert u["failed_login_attempts"] == 0

    def test_successful_login_resets_lockout_state(self, temp_db, user):
        for _ in range(5):
            crud.record_failed_login(user, lockout_threshold=5, lockout_minutes=15, db_path=temp_db)
        crud.record_successful_login(user, db_path=temp_db)
        u = crud.get_user_by_username(user, db_path=temp_db)
        assert u["failed_login_attempts"] == 0
        assert u["locked_until"] is None
        assert u["last_login"] is not None

    def test_unknown_username_returns_none(self, temp_db):
        assert crud.record_failed_login("ghost", 5, 15, db_path=temp_db) is None


class TestSessionTimeout:
    def teardown_method(self):
        SessionManager.logout()

    def test_fresh_session_is_not_expired(self, temp_db, user):
        u = crud.get_user_by_username(user, db_path=temp_db)
        SessionManager.login(u)
        assert SessionManager.is_expired(timeout_minutes=30) is False

    def test_touch_resets_idle_clock(self, temp_db, user):
        u = crud.get_user_by_username(user, db_path=temp_db)
        SessionManager.login(u)
        SessionManager._last_activity = datetime.now(timezone.utc) - timedelta(minutes=45)
        assert SessionManager.is_expired(timeout_minutes=30) is True
        SessionManager.touch()
        assert SessionManager.is_expired(timeout_minutes=30) is False

    def test_no_session_is_never_expired(self):
        SessionManager.logout()
        assert SessionManager.is_expired(timeout_minutes=30) is False
