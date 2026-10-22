"""
tests/test_ui_smoke.py

Automated smoke tests for the GUI layer, run headlessly (QT_QPA_PLATFORM is
forced to "offscreen" so no display is needed — works in CI).

They cover what previously could only be checked by hand: the login flow
(including the forced first-login password change), that every screen for
both roles can actually be constructed, and that unexpected errors are
reported to the user instead of vanishing.
"""

import os

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import logging

import pytest
from PySide6.QtWidgets import QApplication, QLabel

from src.database import crud
from src.database.seed import DEFAULT_ADMIN_PASSWORD, DEFAULT_ADMIN_USERNAME, ensure_default_admin
from src.session.session_manager import SessionManager
from src.utils import error_handling
from src.utils.security import hash_password

pytestmark = pytest.mark.gui


@pytest.fixture(autouse=True)
def _clean_session():
    SessionManager.logout()
    yield
    SessionManager.logout()


@pytest.fixture
def admin_db(temp_db):
    ensure_default_admin(db_path=temp_db)
    return temp_db


@pytest.fixture
def auto_password_change(monkeypatch):
    """Make the forced 'Change Your Password' dialog complete itself."""
    from ui import login_window as lw

    def fake_exec(self):
        self.new_password_field.setText("Sup3r$ecret!")
        self.confirm_password_field.setText("Sup3r$ecret!")
        self._submit()
        return self.result()

    monkeypatch.setattr(lw._ForcePasswordChangeDialog, "exec", fake_exec)


def _login_window(qtbot, db):
    from ui.login_window import LoginWindow

    win = LoginWindow(db_path=db)
    qtbot.addWidget(win)
    return win


# ---------------------------------------------------------------------------
# Login flow
# ---------------------------------------------------------------------------

class TestLoginFlow:
    def test_default_admin_completes_forced_change_then_logs_in(self, qtbot, admin_db, auto_password_change):
        win = _login_window(qtbot, admin_db)
        win.username_field.setText(DEFAULT_ADMIN_USERNAME)
        win.password_field.setText(DEFAULT_ADMIN_PASSWORD)

        with qtbot.waitSignal(win.login_successful, timeout=5000):
            win._attempt_login()

        assert SessionManager.is_authenticated()
        assert SessionManager.current().is_admin
        user = crud.get_user_by_username(DEFAULT_ADMIN_USERNAME, db_path=admin_db)
        assert user["must_change_password"] == 0  # forced change really persisted

    def test_default_password_stops_working_after_change(self, qtbot, admin_db, auto_password_change):
        win = _login_window(qtbot, admin_db)
        win.username_field.setText(DEFAULT_ADMIN_USERNAME)
        win.password_field.setText(DEFAULT_ADMIN_PASSWORD)
        win._attempt_login()
        SessionManager.logout()

        win2 = _login_window(qtbot, admin_db)
        win2.username_field.setText(DEFAULT_ADMIN_USERNAME)
        win2.password_field.setText(DEFAULT_ADMIN_PASSWORD)  # the old default
        win2._attempt_login()
        assert "Invalid username or password" in win2.error_label.text()
        assert not SessionManager.is_authenticated()

    def test_wrong_password_shows_error_and_counts_failure(self, qtbot, admin_db):
        win = _login_window(qtbot, admin_db)
        win.username_field.setText(DEFAULT_ADMIN_USERNAME)
        win.password_field.setText("not-the-password")
        win._attempt_login()

        assert "Invalid username or password" in win.error_label.text()
        assert crud.get_user_by_username(DEFAULT_ADMIN_USERNAME, db_path=admin_db)["failed_login_attempts"] == 1

    def test_empty_fields_are_rejected(self, qtbot, admin_db):
        win = _login_window(qtbot, admin_db)
        win._attempt_login()
        assert "Enter both username and password" in win.error_label.text()

    def test_database_failure_is_reported_on_the_form_not_swallowed(self, qtbot, admin_db, caplog):
        """The original bug class: a DB error inside the Login button handler
        used to make the button silently do nothing."""
        import sqlite3

        conn = sqlite3.connect(admin_db)
        conn.execute("DROP TABLE users")
        conn.commit()
        conn.close()

        win = _login_window(qtbot, admin_db)
        win.username_field.setText("admin")
        win.password_field.setText("whatever123")
        with caplog.at_level(logging.ERROR, logger="fraud_detection_app"):
            win._attempt_login()

        assert "could not be completed" in win.error_label.text()
        assert win.password_field.text() == ""


# ---------------------------------------------------------------------------
# Every screen builds
# ---------------------------------------------------------------------------

def _admin_session(db):
    crud.create_user("smoke_admin", hash_password("Passw0rd!x"), "admin", db_path=db)
    SessionManager.login(crud.get_user_by_username("smoke_admin", db_path=db))
    return SessionManager.current()


def _customer_session(db):
    crud.create_customer("C900", "Smoke Customer", db_path=db)
    crud.create_user("smoke_cust", hash_password("Passw0rd!x"), "customer", customer_id="C900", db_path=db)
    SessionManager.login(crud.get_user_by_username("smoke_cust", db_path=db), display_name="Smoke Customer")
    return SessionManager.current()


class TestScreensBuild:
    def test_every_admin_page_constructs(self, qtbot, temp_db):
        import importlib

        from ui.main_window import NAV_ITEMS

        session = _admin_session(temp_db)
        for key, _label, module, roles in NAV_ITEMS:
            if session.role not in roles:
                continue
            page = importlib.import_module(f"ui.{module}").create_page(session, db_path=temp_db)
            qtbot.addWidget(page)
            assert page is not None, key

    def test_every_customer_page_constructs(self, qtbot, temp_db):
        import importlib

        from ui.main_window import NAV_ITEMS

        session = _customer_session(temp_db)
        for key, _label, module, roles in NAV_ITEMS:
            if session.role not in roles:
                continue
            page = importlib.import_module(f"ui.{module}").create_page(session, db_path=temp_db)
            qtbot.addWidget(page)

    def test_main_window_navigation_never_falls_back_to_placeholder(self, qtbot, temp_db):
        """MainWindow swallows a page's exception and shows a 'failed to
        load' placeholder — so assert that placeholder never appears."""
        from ui.main_window import MainWindow

        _admin_session(temp_db)
        win = MainWindow(db_path=temp_db)
        qtbot.addWidget(win)
        for key in list(win._nav_buttons):
            win._navigate_to(key)
            texts = [lbl.text() for lbl in win.stack.currentWidget().findChildren(QLabel)]
            assert not any("failed to load" in t.lower() for t in texts), f"page '{key}' failed to load"

    def test_customer_sidebar_hides_admin_pages(self, qtbot, temp_db):
        from ui.main_window import MainWindow

        _customer_session(temp_db)
        win = MainWindow(db_path=temp_db)
        qtbot.addWidget(win)
        assert set(win._nav_buttons) == {"dashboard", "transactions", "fraud_alerts"}


# ---------------------------------------------------------------------------
# Global exception reporting
# ---------------------------------------------------------------------------

class TestGlobalErrorHandling:
    def test_handler_logs_and_notifies_user(self, monkeypatch, caplog):
        seen = {}
        monkeypatch.setattr(error_handling, "_dialog_hook", lambda title, msg, details: seen.update(msg=msg, details=details))

        try:
            raise RuntimeError("boom-for-test")
        except RuntimeError as exc:
            with caplog.at_level(logging.CRITICAL, logger="fraud_detection_app"):
                error_handling.handle_exception(type(exc), exc, exc.__traceback__)

        assert "boom-for-test" in seen["details"]
        assert seen["msg"]
        assert any("Unhandled exception" in r.getMessage() for r in caplog.records)

    def test_friendly_message_explains_old_database(self):
        import sqlite3

        msg = error_handling.friendly_message(sqlite3.OperationalError("no such column: last_login"))
        assert "older version" in msg and "no such column" not in msg

    def test_error_reporter_never_raises(self, monkeypatch):
        def broken(*_a):
            raise ValueError("dialog itself is broken")

        monkeypatch.setattr(error_handling, "_dialog_hook", broken)
        try:
            raise KeyError("x")
        except KeyError as exc:
            error_handling.handle_exception(type(exc), exc, exc.__traceback__)  # must not raise

    @pytest.mark.qt_no_exception_capture
    def test_exception_inside_qt_slot_reaches_our_hook(self, qtbot, monkeypatch):
        """The real scenario: an exception in a signal handler must reach
        sys.excepthook (and therefore our handler) instead of vanishing."""
        import sys

        from PySide6.QtCore import QObject, Signal

        captured = []
        monkeypatch.setattr(sys, "excepthook", lambda t, v, tb: captured.append(v))

        class Emitter(QObject):
            fired = Signal()

        def bad_slot():
            raise ValueError("slot exploded")

        e = Emitter()
        e.fired.connect(bad_slot)
        e.fired.emit()
        QApplication.processEvents()

        assert captured and "slot exploded" in str(captured[0])
