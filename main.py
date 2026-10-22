"""
main.py

Single entry point for the Credit Card Fraud Detection System.

Run with:
    python main.py

Boot sequence (Phase 10):
    0. Create the QApplication and install the global exception handlers, so
       ANY later error is logged and shown in a dialog rather than vanishing.
    1. Initialize the SQLite schema (idempotent; also upgrades an older
       database file in place — see src/database/schema.py).
    2. Ensure a default admin login exists on a fresh database (Section 21).
    3. Apply the shared application stylesheet (Section 34).
    4. Show LoginWindow. On successful login, swap in MainWindow (built
       from the current SessionManager user — Section 9).
    5. On Logout, close MainWindow, clear the session, and show a fresh
       LoginWindow again (so no state from the previous session lingers).
"""

import sys

from PySide6.QtWidgets import QApplication, QMessageBox

from config.settings import APP_NAME, LOG_FILE_PATH
from src.database.schema import initialize_schema
from src.database.seed import ensure_default_admin
from src.utils.error_handling import friendly_message, install_global_exception_handlers
from src.utils.logging_setup import get_logger
from ui.login_window import LoginWindow
from ui.main_window import MainWindow
from ui.theme import APP_STYLESHEET

logger = get_logger()


class AppController:
    """Owns the login <-> main-window switch so neither window needs to
    know about the other directly."""

    def __init__(self, app: QApplication):
        self.app = app
        self.login_window = None
        self.main_window = None
        self._show_login()

    def _show_login(self) -> None:
        self.main_window = None
        self.login_window = LoginWindow()
        self.login_window.login_successful.connect(self._show_main_window)
        self.login_window.show()

    def _show_main_window(self) -> None:
        if self.login_window is not None:
            self.login_window.close()
            self.login_window = None

        self.main_window = MainWindow()
        self.main_window.logout_requested.connect(self._show_login)
        self.main_window.show()


def main() -> int:
    logger.info("Application starting.")

    # The QApplication must exist before any message box can be shown, so it
    # is created first — a startup failure (corrupt/locked database, missing
    # write permission) then gets a readable dialog instead of a console
    # traceback that a double-clicked run.bat window closes before you can read.
    app = QApplication(sys.argv)
    app.setApplicationName(APP_NAME)
    install_global_exception_handlers()

    try:
        initialize_schema()
        ensure_default_admin()
    except Exception as exc:  # noqa: BLE001 - reported to the user, then we exit cleanly
        logger.exception("Startup failed while preparing the database.")
        QMessageBox.critical(
            None,
            "Startup Error",
            f"{APP_NAME} could not prepare its database.\n\n{friendly_message(exc)}\n\n"
            f"Technical detail: {exc}\n\nFull details were written to:\n{LOG_FILE_PATH}",
        )
        return 1

    app.setStyleSheet(APP_STYLESHEET)

    controller = AppController(app)  # noqa: F841 - keeps windows alive via references

    logger.info("Login window shown.")
    exit_code = app.exec()
    logger.info("Application exiting with code %s.", exit_code)
    return exit_code


if __name__ == "__main__":
    sys.exit(main())
