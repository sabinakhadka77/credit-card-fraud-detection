"""
ui/investigation.py

Section 28 (Fraud Investigation) — the actual workflow screen, admin only.
Master-detail layout: a filterable case list on the left, and on the
right everything Section 28 asks for in one place — the transaction, the
customer, the customer's recent transaction history, every model
prediction, and the note audit trail — plus action buttons that only ever
offer LEGAL next statuses (src.detection.investigation.allowed_next_statuses),
so this screen can't even attempt an illegal transition.

All mutations go through src/detection/investigation.py (Phase 9), never
straight through crud — that's what enforces the status state machine,
the admin-only authorization check, and the append-only note audit trail.
"""

from __future__ import annotations

from PySide6.QtCore import Qt
from PySide6.QtWidgets import (
    QComboBox,
    QDialog,
    QDialogButtonBox,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QListWidget,
    QListWidgetItem,
    QMessageBox,
    QPushButton,
    QSplitter,
    QTableWidget,
    QTableWidgetItem,
    QTextEdit,
    QVBoxLayout,
    QWidget,
)

from src.detection import investigation as inv
from src.session.session_manager import SessionManager
from src.utils.formatting import format_currency

_ACTION_LABELS = {
    inv.STATUS_UNDER_REVIEW: "Open Investigation",
    inv.STATUS_CONFIRMED_FRAUD: "Confirm Fraud",
    inv.STATUS_FALSE_POSITIVE: "Mark False Positive",
    inv.STATUS_RESOLVED: "Resolve Case",
}


def create_page(session, db_path=None) -> QWidget:
    return _InvestigationPage(db_path=db_path)


class _NoteInputDialog(QDialog):
    """Small reusable prompt for the note/reason text a status change or
    a plain note requires (Section 28)."""

    def __init__(self, title: str, prompt: str, required: bool, parent=None):
        super().__init__(parent)
        self.setWindowTitle(title)
        self.setMinimumWidth(420)
        self.required = required

        layout = QVBoxLayout(self)
        layout.addWidget(QLabel(prompt))

        self.text_edit = QTextEdit()
        self.text_edit.setMinimumHeight(90)
        layout.addWidget(self.text_edit)

        self.error_label = QLabel("")
        self.error_label.setStyleSheet("color: #C62828;")
        layout.addWidget(self.error_label)

        buttons = QDialogButtonBox(QDialogButtonBox.Ok | QDialogButtonBox.Cancel)
        buttons.accepted.connect(self._confirm)
        buttons.rejected.connect(self.reject)
        layout.addWidget(buttons)

        self.note_text = ""

    def _confirm(self) -> None:
        text = self.text_edit.toPlainText().strip()
        if self.required and not text:
            self.error_label.setText("This field is required.")
            return
        self.note_text = text
        self.accept()


class _InvestigationPage(QWidget):
    def __init__(self, db_path=None, parent=None):
        super().__init__(parent)
        self.db_path = db_path
        self.current_case_id: int | None = None
        self._build()
        self._reload_list()

    # ------------------------------------------------------------------
    def _build(self) -> None:
        outer = QVBoxLayout(self)
        outer.setContentsMargins(20, 16, 20, 20)
        outer.setSpacing(12)

        title = QLabel("Fraud Investigation")
        title.setObjectName("PageTitle")
        outer.addWidget(title)

        splitter = QSplitter(Qt.Horizontal)

        # --- Left: case list --------------------------------------------
        left = QWidget()
        left_layout = QVBoxLayout(left)
        left_layout.setContentsMargins(0, 0, 0, 0)

        self.status_filter = QComboBox()
        self.status_filter.addItem("All Open", "__open__")
        self.status_filter.addItem("All Statuses", None)
        for status in inv.CASE_STATUSES:
            self.status_filter.addItem(status, status)
        self.status_filter.currentIndexChanged.connect(self._reload_list)
        left_layout.addWidget(self.status_filter)

        self.case_list = QListWidget()
        self.case_list.currentItemChanged.connect(self._on_case_selected)
        left_layout.addWidget(self.case_list)

        splitter.addWidget(left)

        # --- Right: case detail ------------------------------------------
        right = QWidget()
        right_layout = QVBoxLayout(right)

        self.detail_header = QLabel("Select a case from the list.")
        self.detail_header.setObjectName("SectionTitle")
        self.detail_header.setWordWrap(True)
        right_layout.addWidget(self.detail_header)

        self.detail_info = QLabel("")
        self.detail_info.setWordWrap(True)
        right_layout.addWidget(self.detail_info)

        reasons_label = QLabel("Why This Was Flagged")
        reasons_label.setObjectName("SectionTitle")
        right_layout.addWidget(reasons_label)
        self.reasons_view = QLabel("")
        self.reasons_view.setWordWrap(True)
        self.reasons_view.setStyleSheet(
            "background-color: #FFF8E1; border: 1px solid #F0DFA0; border-radius: 6px; padding: 8px;"
        )
        right_layout.addWidget(self.reasons_view)

        history_label = QLabel("Customer's Recent Transactions")
        history_label.setObjectName("SectionTitle")
        right_layout.addWidget(history_label)
        self.history_table = QTableWidget(0, 4)
        self.history_table.setHorizontalHeaderLabels(["Date", "Amount", "Merchant", "Status"])
        self.history_table.horizontalHeader().setSectionResizeMode(QHeaderView.Stretch)
        self.history_table.verticalHeader().setVisible(False)
        self.history_table.setEditTriggers(QTableWidget.NoEditTriggers)
        self.history_table.setMaximumHeight(140)
        right_layout.addWidget(self.history_table)

        notes_label = QLabel("Investigation Notes (audit trail)")
        notes_label.setObjectName("SectionTitle")
        right_layout.addWidget(notes_label)
        self.notes_view = QTextEdit()
        self.notes_view.setReadOnly(True)
        self.notes_view.setMaximumHeight(140)
        right_layout.addWidget(self.notes_view)

        actions_row = QHBoxLayout()
        self.add_note_btn = QPushButton("Add Note")
        self.add_note_btn.setObjectName("SecondaryButton")
        self.add_note_btn.clicked.connect(self._add_note)
        actions_row.addWidget(self.add_note_btn)
        self.alert_customer_btn = QPushButton("Alert Customer")
        self.alert_customer_btn.setObjectName("SecondaryButton")
        self.alert_customer_btn.setToolTip(
            "Send the customer the specific reasons this transaction was flagged "
            "(no live SMS/email gateway — this is logged and recorded as a case note)."
        )
        self.alert_customer_btn.clicked.connect(self._alert_customer)
        self.alert_customer_btn.setEnabled(False)
        actions_row.addWidget(self.alert_customer_btn)
        self.action_buttons_container = QHBoxLayout()
        actions_row.addLayout(self.action_buttons_container)
        actions_row.addStretch()
        right_layout.addLayout(actions_row)
        right_layout.addStretch()

        splitter.addWidget(right)
        splitter.setSizes([280, 700])
        outer.addWidget(splitter)

    # ------------------------------------------------------------------
    def _reload_list(self) -> None:
        self.case_list.clear()
        status = self.status_filter.currentData()
        if status == "__open__":
            cases = inv.list_cases(db_path=self.db_path)
            cases = [c for c in cases if c["status"] != inv.STATUS_RESOLVED]
        else:
            cases = inv.list_cases(status=status, db_path=self.db_path)

        for case in cases:
            item = QListWidgetItem(
                f"#{case['case_id']} · {case['customer_name']} · {case['risk_level']} · {case['status']}"
            )
            item.setData(Qt.UserRole, case["case_id"])
            self.case_list.addItem(item)

        if not cases:
            self.current_case_id = None
            self._clear_detail()

    def _on_case_selected(self, current, _previous) -> None:
        if current is None:
            return
        self.current_case_id = current.data(Qt.UserRole)
        self._reload_detail()

    def _clear_detail(self) -> None:
        self.detail_header.setText("Select a case from the list.")
        self.detail_info.setText("")
        self.reasons_view.setText("")
        self.history_table.setRowCount(0)
        self.notes_view.setPlainText("")
        self.alert_customer_btn.setEnabled(False)
        self._rebuild_action_buttons(None)

    def _reload_detail(self) -> None:
        if self.current_case_id is None:
            self._clear_detail()
            return
        try:
            detail = inv.get_case_detail(self.current_case_id, db_path=self.db_path)
        except inv.CaseNotFoundError:
            self._clear_detail()
            return

        case = detail.case
        txn = detail.transaction or {}
        cust = detail.customer or {}
        pred = detail.latest_prediction or {}

        self.detail_header.setText(
            f"Case #{case['case_id']} — {cust.get('full_name', case['customer_id'])} — {case['status']}"
        )
        self.detail_info.setText(
            f"<b>Transaction:</b> {case['transaction_id']} &nbsp;·&nbsp; "
            f"<b>Amount:</b> {format_currency(txn.get('amount', 0))}<br>"
            f"<b>Risk Level:</b> {case['risk_level']} &nbsp;·&nbsp; "
            f"<b>Fraud Probability:</b> {case['fraud_probability'] * 100:.1f}% &nbsp;·&nbsp; "
            f"<b>Model:</b> {pred.get('model_name', '—')}<br>"
            f"<b>Merchant:</b> {txn.get('merchant', '—')} &nbsp;·&nbsp; "
            f"<b>Location:</b> {txn.get('location', '—')} &nbsp;·&nbsp; "
            f"<b>Device:</b> {txn.get('device', '—')}<br>"
            f"<b>Opened:</b> {case['created_at']} &nbsp;·&nbsp; <b>Last Updated:</b> {case['updated_at']}"
        )

        reasons = case.get("reasons") or []
        if reasons:
            # First two entries are always the ML-vs-rule-engine summary lines
            # (fraud_detector.py); the rest are the specific triggered rules —
            # location, velocity/spending frequency, amount, device, time, etc.
            self.reasons_view.setText("<br>".join(f"• {r}" for r in reasons))
        else:
            self.reasons_view.setText("No specific reasons were recorded for this case.")
        self.alert_customer_btn.setEnabled(bool(cust))

        self.history_table.setRowCount(len(detail.customer_recent_transactions))
        for row, t in enumerate(detail.customer_recent_transactions):
            self.history_table.setItem(row, 0, QTableWidgetItem(t["transaction_time"]))
            self.history_table.setItem(row, 1, QTableWidgetItem(format_currency(t["amount"])))
            self.history_table.setItem(row, 2, QTableWidgetItem(t.get("merchant", "")))
            self.history_table.setItem(row, 3, QTableWidgetItem(t["status"]))

        if detail.notes:
            self.notes_view.setPlainText(
                "\n\n".join(
                    f"[{n['created_at']}] {n['investigator_username']}: {n['note_text']}"
                    for n in detail.notes
                )
            )
        else:
            self.notes_view.setPlainText("No notes yet.")

        self._rebuild_action_buttons(case["status"])

    def _rebuild_action_buttons(self, current_status) -> None:
        while self.action_buttons_container.count():
            item = self.action_buttons_container.takeAt(0)
            if item.widget():
                item.widget().deleteLater()

        self.add_note_btn.setEnabled(current_status is not None)

        if current_status is None:
            return

        for next_status in inv.allowed_next_statuses(current_status):
            btn = QPushButton(_ACTION_LABELS.get(next_status, next_status))
            if next_status == inv.STATUS_CONFIRMED_FRAUD:
                btn.setObjectName("DangerButton")
            btn.clicked.connect(lambda _, s=next_status: self._transition(s))
            self.action_buttons_container.addWidget(btn)

    # ------------------------------------------------------------------
    def _transition(self, new_status: str) -> None:
        if self.current_case_id is None:
            return
        requires_reason = new_status in (
            inv.STATUS_CONFIRMED_FRAUD, inv.STATUS_FALSE_POSITIVE, inv.STATUS_RESOLVED,
        )
        prompt = {
            inv.STATUS_UNDER_REVIEW: "Add an opening note (optional):",
            inv.STATUS_CONFIRMED_FRAUD: "Document why this is confirmed fraud:",
            inv.STATUS_FALSE_POSITIVE: "Document why this is a false positive:",
            inv.STATUS_RESOLVED: "Resolution note:",
        }.get(new_status, "Note:")

        dialog = _NoteInputDialog(
            _ACTION_LABELS.get(new_status, new_status), prompt, required=requires_reason, parent=self
        )
        if dialog.exec() != QDialog.Accepted:
            return

        investigator = SessionManager.current().username

        try:
            if new_status == inv.STATUS_UNDER_REVIEW:
                inv.open_investigation(self.current_case_id, investigator, db_path=self.db_path)
            elif new_status == inv.STATUS_CONFIRMED_FRAUD:
                inv.confirm_fraud(self.current_case_id, investigator, dialog.note_text, db_path=self.db_path)
            elif new_status == inv.STATUS_FALSE_POSITIVE:
                inv.mark_false_positive(self.current_case_id, investigator, dialog.note_text, db_path=self.db_path)
            elif new_status == inv.STATUS_RESOLVED:
                inv.resolve_case(self.current_case_id, investigator, dialog.note_text, db_path=self.db_path)
        except (inv.InvalidStatusTransitionError, inv.InvestigatorNotAuthorizedError, inv.EmptyNoteError) as exc:
            QMessageBox.warning(self, "Cannot Update Case", str(exc))
            return

        self._reload_list()
        self._reload_detail()

    def _add_note(self) -> None:
        if self.current_case_id is None:
            return
        dialog = _NoteInputDialog("Add Note", "Investigation note:", required=True, parent=self)
        if dialog.exec() != QDialog.Accepted:
            return

        investigator = SessionManager.current().username

        try:
            inv.add_note(self.current_case_id, investigator, dialog.note_text, db_path=self.db_path)
        except (inv.EmptyNoteError, inv.InvestigatorNotAuthorizedError) as exc:
            QMessageBox.warning(self, "Cannot Add Note", str(exc))
            return

        self._reload_detail()

    def _alert_customer(self) -> None:
        """Send the customer the SPECIFIC reasons this transaction was
        flagged (location, velocity/spending frequency, amount, device,
        etc. — pulled straight from fraud_detector's rule engine, never a
        bare probability number). No live SMS/email gateway exists in this
        project (see README "Known gaps"), so this is simulated: the exact
        message is shown to the investigator, logged, and permanently
        recorded as a case note with a full audit-log entry — independent
        of whatever status the case is currently in."""
        if self.current_case_id is None:
            return
        investigator = SessionManager.current().username
        try:
            result = inv.notify_customer(self.current_case_id, investigator, db_path=self.db_path)
        except (inv.CaseNotFoundError, inv.InvestigatorNotAuthorizedError) as exc:
            QMessageBox.warning(self, "Cannot Alert Customer", str(exc))
            return

        if result["channel"] == "no contact info on file":
            QMessageBox.warning(
                self, "No Contact Info On File",
                "This customer has no email or phone on file, so no alert could actually be sent. "
                "The attempt (with the flag reasons) was still recorded as a case note.",
            )
        else:
            QMessageBox.information(
                self, "Customer Alert Sent (Simulated)",
                f"No live SMS/email gateway is connected in this prototype, so nothing was actually "
                f"sent — but the message below was logged and recorded as a permanent case note, "
                f"exactly as a real alert would be:\n\n"
                f"Channel: simulated {result['channel']} to {result['destination']}\n\n"
                f"{result['message']}",
            )
        self._reload_detail()
