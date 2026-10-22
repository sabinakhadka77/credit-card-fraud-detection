"""
ui/login_window.py

Section 9 — local authentication. Verifies a username/password against
`users` (password hashed with PBKDF2, src/utils/security.py), establishes
the SessionManager on success, and emits `login_successful` for main.py to
switch to MainWindow. Never stores or logs a plaintext password (Section
35/37) — only the username of failed/successful attempts is logged.
"""

from __future__ import annotations

from datetime import datetime, timezone

from PySide6.QtCore import Qt, Signal
from PySide6.QtWidgets import (
    QDialog,
    QDialogButtonBox,
    QFormLayout,
    QFrame,
    QLabel,
    QLineEdit,
    QPushButton,
    QVBoxLayout,
    QWidget,
)

from config.settings import (
    ACADEMIC_DISCLAIMER,
    APP_NAME,
    APP_VERSION,
    FAILED_LOGIN_LOCKOUT_THRESHOLD,
    LOGIN_LOCKOUT_MINUTES,
)
from src.database import crud
from src.session.session_manager import SessionManager
from src.utils.error_handling import friendly_message
from src.utils.logging_setup import get_logger
from src.utils.security import hash_password, verify_password

logger = get_logger()

MIN_PASSWORD_LENGTH = 8


class _ForcePasswordChangeDialog(QDialog):
    """Doc item 10: the default admin account (and any account created
    with must_change_password=True) cannot proceed past login without
    setting a new password first. Not dismissable via Cancel — declining
    simply aborts the login, exactly as if the person hadn't logged in."""

    def __init__(self, username: str, old_password_hash: str, parent=None):
        super().__init__(parent)
        self.username = username
        self.old_password_hash = old_password_hash
        self.new_password_hash: str | None = None
        self.setWindowTitle("Change Your Password")
        self.setMinimumWidth(380)
        self.setModal(True)

        form = QFormLayout(self)
        note = QLabel(
            "This account is using a default/temporary password and must set a new "
            "one before continuing."
        )
        note.setWordWrap(True)
        form.addRow(note)

        self.new_password_field = QLineEdit()
        self.new_password_field.setEchoMode(QLineEdit.Password)
        form.addRow("New Password", self.new_password_field)

        self.confirm_password_field = QLineEdit()
        self.confirm_password_field.setEchoMode(QLineEdit.Password)
        form.addRow("Confirm Password", self.confirm_password_field)

        self.error_label = QLabel("")
        self.error_label.setStyleSheet("color: #C62828;")
        self.error_label.setWordWrap(True)
        form.addRow(self.error_label)

        buttons = QDialogButtonBox(QDialogButtonBox.Ok)
        buttons.button(QDialogButtonBox.Ok).setText("Set New Password")
        buttons.accepted.connect(self._submit)
        form.addRow(buttons)

    def _submit(self) -> None:
        new_password = self.new_password_field.text()
        confirm = self.confirm_password_field.text()

        if len(new_password) < MIN_PASSWORD_LENGTH:
            self.error_label.setText(f"Password must be at least {MIN_PASSWORD_LENGTH} characters.")
            return
        if new_password != confirm:
            self.error_label.setText("Passwords do not match.")
            return
        if verify_password(new_password, self.old_password_hash):
            self.error_label.setText("New password must be different from the current one.")
            return

        self.new_password_hash = hash_password(new_password)
        self.accept()


class LoginWindow(QWidget):
    """Standalone login screen. main.py shows this first; on
    `login_successful` it swaps in MainWindow and closes this window."""

    login_successful = Signal()

    def __init__(self, db_path=None, parent=None):
        super().__init__(parent)
        self.db_path = db_path
        self.setWindowTitle(f"{APP_NAME} — Login")
        self.resize(420, 480)
        self._build_ui()

    def _build_ui(self) -> None:
        outer = QVBoxLayout(self)
        outer.setAlignment(Qt.AlignCenter)

        card = QFrame(self)
        card.setObjectName("Card")
        card.setFixedWidth(360)
        card_layout = QVBoxLayout(card)
        card_layout.setContentsMargins(28, 28, 28, 24)
        card_layout.setSpacing(10)

        title = QLabel(APP_NAME)
        title.setObjectName("PageTitle")
        title.setWordWrap(True)
        title.setAlignment(Qt.AlignCenter)

        subtitle = QLabel(f"v{APP_VERSION} — Bank Officer / Customer Login")
        subtitle.setAlignment(Qt.AlignCenter)
        subtitle.setStyleSheet("color: #6B7688; font-size: 11px;")

        card_layout.addWidget(title)
        card_layout.addWidget(subtitle)
        card_layout.addSpacing(12)

        self.username_field = QLineEdit()
        self.username_field.setPlaceholderText("Username")
        card_layout.addWidget(self.username_field)

        self.password_field = QLineEdit()
        self.password_field.setPlaceholderText("Password")
        self.password_field.setEchoMode(QLineEdit.Password)
        self.password_field.returnPressed.connect(self._attempt_login)
        card_layout.addWidget(self.password_field)

        self.error_label = QLabel("")
        self.error_label.setStyleSheet("color: #C62828; font-size: 12px;")
        self.error_label.setWordWrap(True)
        card_layout.addWidget(self.error_label)

        login_button = QPushButton("Login")
        login_button.clicked.connect(self._attempt_login)
        card_layout.addWidget(login_button)

        card_layout.addSpacing(16)
        disclaimer = QLabel(ACADEMIC_DISCLAIMER)
        disclaimer.setWordWrap(True)
        disclaimer.setStyleSheet("color: #9AA4B2; font-size: 10px;")
        card_layout.addWidget(disclaimer)

        outer.addWidget(card, alignment=Qt.AlignCenter)

    def _attempt_login(self) -> None:
        """Slot for the Login button / Enter key. Any unexpected error (for
        example a database problem) is logged and shown on the form — a
        raw exception inside a Qt slot would otherwise make the button
        appear to do nothing."""
        try:
            self._attempt_login_impl()
        except Exception as exc:  # noqa: BLE001 - surfaced to the user, never silent
            logger.exception("Login failed with an unexpected error for '%s'.", self.username_field.text().strip())
            self.password_field.clear()
            self.error_label.setText(
                f"Login could not be completed. {friendly_message(exc)} "
                "(Details were written to logs/app.log.)"
            )

    def _attempt_login_impl(self) -> None:
        username = self.username_field.text().strip()
        password = self.password_field.text()
        self.error_label.setText("")

        if not username or not password:
            self.error_label.setText("Enter both username and password.")
            return

        user = crud.get_user_by_username(username, db_path=self.db_path)

        # Section 11: an account locked from repeated failures stays locked
        # until locked_until passes, even with the correct password.
        if user is not None and user.get("locked_until"):
            locked_until = datetime.fromisoformat(user["locked_until"])
            if locked_until.tzinfo is None:
                locked_until = locked_until.replace(tzinfo=timezone.utc)
            if datetime.now(timezone.utc) < locked_until:
                minutes_left = max(1, int((locked_until - datetime.now(timezone.utc)).total_seconds() // 60) + 1)
                logger.warning("Login rejected for locked-out account '%s'.", username)
                self.error_label.setText(
                    f"This account is temporarily locked due to repeated failed login attempts. "
                    f"Try again in about {minutes_left} minute(s)."
                )
                self.password_field.clear()
                return

        if user is None or not verify_password(password, user["password_hash"]):
            if user is not None:
                crud.record_failed_login(
                    username, FAILED_LOGIN_LOCKOUT_THRESHOLD, LOGIN_LOCKOUT_MINUTES, db_path=self.db_path
                )
            logger.warning("Failed login attempt for username '%s'.", username)
            self.error_label.setText("Invalid username or password.")
            self.password_field.clear()
            return

        if user["status"] != "active":
            logger.warning("Login rejected for inactive account '%s'.", username)
            self.error_label.setText("This account is inactive. Contact the bank administrator.")
            return

        if user.get("must_change_password"):
            dialog = _ForcePasswordChangeDialog(username, user["password_hash"], parent=self)
            if dialog.exec() != QDialog.Accepted or dialog.new_password_hash is None:
                self.error_label.setText("You must set a new password to continue.")
                self.password_field.clear()
                return
            crud.set_password(username, dialog.new_password_hash, db_path=self.db_path)
            crud.add_audit_log(
                username, "FORCED_PASSWORD_CHANGE", "user", username,
                "Password changed on first login (was using default/temporary password)",
                db_path=self.db_path,
            )
            logger.info("User '%s' completed forced password change.", username)
            user = crud.get_user_by_username(username, db_path=self.db_path)

        display_name = username
        if user["role"] == "customer" and user["customer_id"]:
            customer = crud.get_customer(user["customer_id"], db_path=self.db_path)
            if customer is None:
                logger.error(
                    "Login blocked: user '%s' references missing customer '%s'.",
                    username, user["customer_id"],
                )
                self.error_label.setText("This account is not linked to a valid customer record.")
                return
            if customer["status"] != "active":
                self.error_label.setText("Your account is inactive. Contact the bank.")
                return
            display_name = customer["full_name"]

        SessionManager.login(user, display_name=display_name)
        crud.record_successful_login(username, db_path=self.db_path)
        crud.add_audit_log(username, "LOGIN", "user", username, f"{user['role']} login", db_path=self.db_path)
        logger.info("User '%s' (%s) logged in.", username, user["role"])
        self.password_field.clear()
        self.login_successful.emit()

    def closeEvent(self, event) -> None:  # noqa: N802 - Qt override
        event.accept()
