"""
src/utils/error_handling.py

Make unexpected errors VISIBLE instead of silent.

Why this exists: in a PySide6 desktop app, an exception raised inside a
button/signal handler does not crash the program — Python just prints a
traceback to the console (which a double-clicked run.bat window or a
packaged .exe never shows) and the window simply "does nothing". For a user
that is indistinguishable from a frozen app, and it hides the real cause.

install_global_exception_handlers() routes every uncaught exception (main
thread via sys.excepthook, worker threads via threading.excepthook) to:

  1. the application log (logs/app.log) with the full traceback, and
  2. a message box for the user (main/GUI thread only) that says what
     happened in plain language and where the log is.

Passwords are never logged: only the exception itself and its traceback are.
"""

from __future__ import annotations

import sqlite3
import sys
import threading
import traceback
from types import TracebackType
from typing import Callable, Optional

from config.settings import LOG_FILE_PATH
from src.utils.logging_setup import get_logger

logger = get_logger()

_installed = False
_dialog_open = False

# Overridable in tests so no real dialog is ever shown headlessly.
_dialog_hook: Optional[Callable[[str, str, str], None]] = None


def friendly_message(exc: BaseException) -> str:
    """One or two plain-language sentences for the user (never a raw traceback)."""
    if isinstance(exc, sqlite3.OperationalError):
        text = str(exc).lower()
        if "no such column" in text or "no such table" in text:
            return (
                "The database file was created by an older version of the application and is "
                "missing something this version needs. Restart the application so it can "
                "upgrade the database automatically; if this keeps happening, contact the "
                "developer with the log file."
            )
        if "locked" in text:
            return "The database is busy or locked by another program. Close other copies of the app and try again."
    if isinstance(exc, PermissionError):
        return "The application doesn't have permission to read or write a file it needs."
    if isinstance(exc, FileNotFoundError):
        return f"A file the application needs could not be found: {exc.filename or exc}."
    return "An unexpected error occurred. The action you just tried did not complete."


def _show_dialog(title: str, message: str, details: str) -> None:
    """Show a critical message box — only ever from the GUI thread, and only
    one at a time (a bad timer tick could otherwise raise hundreds)."""
    global _dialog_open
    if _dialog_hook is not None:
        _dialog_hook(title, message, details)
        return
    try:
        from PySide6.QtCore import QThread
        from PySide6.QtWidgets import QApplication, QMessageBox
    except Exception:  # pragma: no cover - Qt not importable: log-only mode
        return

    app = QApplication.instance()
    if app is None or QThread.currentThread() is not app.thread() or _dialog_open:
        return

    _dialog_open = True
    try:
        box = QMessageBox()
        box.setIcon(QMessageBox.Critical)
        box.setWindowTitle(title)
        box.setText(message)
        box.setInformativeText(f"Details were saved to:\n{LOG_FILE_PATH}")
        box.setDetailedText(details)
        box.exec()
    finally:
        _dialog_open = False


def handle_exception(
    exc_type: type[BaseException], exc_value: BaseException, exc_tb: Optional[TracebackType]
) -> None:
    """sys.excepthook replacement."""
    if issubclass(exc_type, KeyboardInterrupt):
        sys.__excepthook__(exc_type, exc_value, exc_tb)
        return

    details = "".join(traceback.format_exception(exc_type, exc_value, exc_tb))
    logger.critical("Unhandled exception:\n%s", details)
    try:
        _show_dialog("Something went wrong", friendly_message(exc_value), details)
    except Exception:  # noqa: BLE001 - the error reporter itself must never raise
        logger.exception("Failed to display the error dialog.")


def _handle_thread_exception(args: "threading.ExceptHookArgs") -> None:
    """threading.excepthook replacement — log only; a worker thread must not
    open GUI widgets."""
    if args.exc_type is SystemExit:
        return
    details = "".join(traceback.format_exception(args.exc_type, args.exc_value, args.exc_traceback))
    thread_name = args.thread.name if args.thread else "unknown"
    logger.critical("Unhandled exception in thread '%s':\n%s", thread_name, details)


def install_global_exception_handlers() -> None:
    """Idempotent. Call once, right after the QApplication is created."""
    global _installed
    if _installed:
        return
    sys.excepthook = handle_exception
    threading.excepthook = _handle_thread_exception
    _installed = True
    logger.info("Global exception handlers installed.")
