"""
ui/main_window.py

Section 34 — the main application shell shown after a successful login:
a sidebar for navigation, a stacked content area, and a top bar showing
who's logged in.

Pages are loaded lazily and defensively: each nav item names a ui.<module>
that is expected to expose `create_page(session) -> QWidget`. If that
module/page hasn't been built yet, or fails to import for any reason, a
"Coming soon" placeholder is shown instead of crashing the whole shell —
this lets the shell exist (and be tested) independently of how many of the
individual screens have been implemented so far, and later phases only
ever have to add the missing ui/<module>.py, never touch this file.

Every page is constructed with the CURRENT SessionManager user (Section 9)
and is responsible for filtering its own data by session.customer_id when
session.is_customer — this file only decides WHICH pages a role may see,
not what each page shows once it's on screen.
"""

from __future__ import annotations

import importlib

from PySide6.QtCore import Qt, QTimer, Signal
from PySide6.QtWidgets import (
    QButtonGroup,
    QFrame,
    QHBoxLayout,
    QLabel,
    QMainWindow,
    QMessageBox,
    QPushButton,
    QStackedWidget,
    QVBoxLayout,
    QWidget,
)

from config.settings import APP_NAME, APP_VERSION, SESSION_TIMEOUT_MINUTES
from src.session.session_manager import SessionManager
from src.utils.logging_setup import get_logger

logger = get_logger()

# (key, sidebar label, ui module name, roles allowed to see it)
NAV_ITEMS = [
    ("dashboard", "Dashboard", "dashboard", {"admin", "customer"}),
    ("customers", "Customers", "customers", {"admin"}),
    ("cards", "Cards", "cards", {"admin"}),
    ("transactions", "Transactions", "transactions", {"admin", "customer"}),
    ("live_monitor", "Live Monitor", "live_monitor", {"admin"}),
    ("fraud_alerts", "Fraud Alerts", "fraud_alerts", {"admin", "customer"}),
    ("investigation", "Fraud Investigation", "investigation", {"admin"}),
    ("model_training", "Model Training", "model_training", {"admin"}),
    ("model_evaluation", "Model Evaluation", "model_evaluation", {"admin"}),
    ("reports", "Reports", "reports", {"admin"}),
    ("settings", "Settings", "settings", {"admin"}),
]


def _placeholder_page(label: str, detail: str = "") -> QWidget:
    w = QWidget()
    layout = QVBoxLayout(w)
    layout.setAlignment(Qt.AlignCenter)
    title = QLabel(f"{label}")
    title.setObjectName("PageTitle")
    title.setAlignment(Qt.AlignCenter)
    msg = QLabel(detail or "This screen is coming in a later development phase.")
    msg.setAlignment(Qt.AlignCenter)
    msg.setStyleSheet("color: #6B7688;")
    layout.addWidget(title)
    layout.addWidget(msg)
    return w


class MainWindow(QMainWindow):
    """Post-login application shell (Section 34)."""

    logout_requested = Signal()

    def __init__(self, db_path=None, parent=None):
        super().__init__(parent)
        self.db_path = db_path
        self.session = SessionManager.current()
        self.setWindowTitle(f"{APP_NAME} v{APP_VERSION}")
        self.resize(1200, 760)

        self._pages: dict[str, QWidget] = {}
        self._nav_buttons: dict[str, QPushButton] = {}

        self._build_ui()
        self._navigate_to("dashboard")

        # Section 11: idle-session timeout. Checked periodically rather than
        # tied to individual mouse/key events -- simple and reliable, and
        # page navigation (the most meaningful "still using the app"
        # signal) already calls SessionManager.touch() via _navigate_to().
        self._session_timer = QTimer(self)
        self._session_timer.setInterval(30_000)  # check every 30s
        self._session_timer.timeout.connect(self._check_session_timeout)
        self._session_timer.start()

    # ------------------------------------------------------------------
    def _visible_nav_items(self):
        return [item for item in NAV_ITEMS if self.session.role in item[3]]

    def _build_ui(self) -> None:
        central = QWidget(self)
        root = QHBoxLayout(central)
        root.setContentsMargins(0, 0, 0, 0)
        root.setSpacing(0)

        root.addWidget(self._build_sidebar())

        right = QVBoxLayout()
        right.setContentsMargins(0, 0, 0, 0)
        right.setSpacing(0)
        right.addWidget(self._build_topbar())

        self.stack = QStackedWidget()
        right.addWidget(self.stack)

        right_container = QWidget()
        right_container.setLayout(right)
        root.addWidget(right_container, stretch=1)

        self.setCentralWidget(central)

    def _build_sidebar(self) -> QWidget:
        sidebar = QFrame()
        sidebar.setObjectName("Sidebar")
        sidebar.setFixedWidth(220)
        layout = QVBoxLayout(sidebar)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(0)

        title = QLabel(APP_NAME)
        title.setObjectName("SidebarTitle")
        title.setWordWrap(True)
        subtitle = QLabel("Fraud Detection")
        subtitle.setObjectName("SidebarSubtitle")
        layout.addWidget(title)
        layout.addWidget(subtitle)

        self._nav_group = QButtonGroup(self)
        self._nav_group.setExclusive(True)

        for key, label, _module, _roles in self._visible_nav_items():
            btn = QPushButton(label)
            btn.setCheckable(True)
            btn.setCursor(Qt.PointingHandCursor)
            btn.clicked.connect(lambda checked, k=key: self._navigate_to(k))
            self._nav_group.addButton(btn)
            self._nav_buttons[key] = btn
            layout.addWidget(btn)

        layout.addStretch()

        logout_btn = QPushButton("Logout")
        logout_btn.setObjectName("SecondaryButton")
        logout_btn.setStyleSheet("margin: 12px; color: #E8EDF5; border-color: #4A6491;")
        logout_btn.clicked.connect(self._handle_logout)
        layout.addWidget(logout_btn)

        return sidebar

    def _build_topbar(self) -> QWidget:
        bar = QFrame()
        bar.setObjectName("TopBar")
        bar.setFixedHeight(52)
        layout = QHBoxLayout(bar)
        layout.setContentsMargins(20, 0, 20, 0)

        self.page_title_label = QLabel("")
        self.page_title_label.setStyleSheet("font-weight: 700; font-size: 15px;")
        layout.addWidget(self.page_title_label)
        layout.addStretch()

        role_display = "Bank Officer" if self.session.is_admin else "Customer"
        user_label = QLabel(f"{self.session.display_name}  ·  {role_display}")
        user_label.setStyleSheet("color: #4A5568;")
        layout.addWidget(user_label)

        return bar

    # ------------------------------------------------------------------
    def _navigate_to(self, key: str) -> None:
        SessionManager.touch()
        if key not in self._pages:
            self._pages[key] = self._load_page(key)
            self.stack.addWidget(self._pages[key])

        self.stack.setCurrentWidget(self._pages[key])
        if key in self._nav_buttons:
            self._nav_buttons[key].setChecked(True)
        label = next((l for k, l, m, r in NAV_ITEMS if k == key), key.title())
        self.page_title_label.setText(label)

    def _check_session_timeout(self) -> None:
        if SessionManager.is_expired(SESSION_TIMEOUT_MINUTES):
            logger.info(
                "Session for '%s' expired after %d minute(s) of inactivity; logging out.",
                self.session.username, SESSION_TIMEOUT_MINUTES,
            )
            self._session_timer.stop()
            self._cleanup_pages()
            SessionManager.logout()
            QMessageBox.information(
                self, "Session Expired",
                f"You've been logged out after {SESSION_TIMEOUT_MINUTES} minutes of inactivity.",
            )
            self.logout_requested.emit()

    def _load_page(self, key: str) -> QWidget:
        spec = next((item for item in NAV_ITEMS if item[0] == key), None)
        if spec is None:
            return _placeholder_page(key.title())

        _key, label, module_name, _roles = spec
        try:
            module = importlib.import_module(f"ui.{module_name}")
            create_page = getattr(module, "create_page")
        except (ImportError, AttributeError) as exc:
            logger.info("Page '%s' not available yet (%s); showing placeholder.", module_name, exc)
            return _placeholder_page(label)

        try:
            return create_page(self.session, db_path=self.db_path)
        except Exception:
            logger.exception("Failed to build page '%s'.", module_name)
            return _placeholder_page(label, "This screen failed to load. Check the application log.")

    def refresh_current_page(self) -> None:
        """Rebuild the currently visible page from scratch — used after an
        action elsewhere (e.g. Settings changing the active model) that
        should be reflected immediately without a full app restart."""
        for key, widget in list(self._pages.items()):
            if self.stack.currentWidget() is widget:
                self.stack.removeWidget(widget)
                widget.deleteLater()
                del self._pages[key]
                self._navigate_to(key)
                break

    # ------------------------------------------------------------------
    def _handle_logout(self) -> None:
        logger.info("User '%s' logged out.", self.session.username)
        self._session_timer.stop()
        self._cleanup_pages()
        SessionManager.logout()
        self.logout_requested.emit()

    def _cleanup_pages(self) -> None:
        """Give any page holding a background resource (e.g. the Live
        Monitor's simulator QThread) a chance to shut it down before this
        window goes away — prevents 'QThread destroyed while running'
        crashes on logout/close (Section 22A)."""
        for widget in self._pages.values():
            cleanup = getattr(widget, "cleanup", None)
            if callable(cleanup):
                try:
                    cleanup()
                except Exception:
                    logger.exception("Error cleaning up page %r.", widget)

    def closeEvent(self, event) -> None:  # noqa: N802 - Qt override
        self._cleanup_pages()
        event.accept()
