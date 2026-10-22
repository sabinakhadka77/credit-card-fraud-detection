"""
ui/fraud_alerts.py

Section 27 (Fraud Alert System) — a read-mostly list of fraud cases/alerts.
Admin sees every case with a status filter; a customer sees only cases
tied to their OWN customer_id (Section 9) and cannot change anything here
— taking action on a case (status changes, notes) is the Fraud
Investigation screen's job (ui/investigation.py, admin-only), matching the
distinct roles Section 27 (raise/display an alert) and Section 28
(investigate it) describe.
"""

from __future__ import annotations

from PySide6.QtWidgets import (
    QComboBox,
    QDialog,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QMessageBox,
    QPushButton,
    QTableWidget,
    QTableWidgetItem,
    QTextEdit,
    QVBoxLayout,
    QWidget,
)

from src.database import crud
from src.detection import investigation as inv
from src.utils.formatting import format_currency
from ui.theme import RISK_COLORS


def create_page(session, db_path=None) -> QWidget:
    return _FraudAlertsPage(session, db_path=db_path)


class _CaseDetailDialog(QDialog):
    def __init__(self, case_id: int, session=None, db_path=None, parent=None):
        super().__init__(parent)
        self.case_id = case_id
        self.session = session
        self.db_path = db_path
        self.setWindowTitle(f"Fraud Case #{case_id}")
        self.setMinimumWidth(480)
        detail = inv.get_case_detail(case_id, db_path=db_path)
        self._reasons = detail.case.get("reasons") or []

        layout = QVBoxLayout(self)

        txn = detail.transaction or {}
        cust = detail.customer or {}
        header = QLabel(
            f"<b>{cust.get('full_name', detail.case['customer_id'])}</b> — "
            f"{detail.case['transaction_id']} — {format_currency(txn.get('amount', 0))}"
        )
        header.setWordWrap(True)
        layout.addWidget(header)

        info = QLabel(
            f"Risk Level: <b>{detail.case['risk_level']}</b> &nbsp;·&nbsp; "
            f"Fraud Probability: <b>{detail.case['fraud_probability'] * 100:.1f}%</b> &nbsp;·&nbsp; "
            f"Status: <b>{detail.case['status']}</b><br>"
            f"Merchant: {txn.get('merchant', '—')} &nbsp;·&nbsp; "
            f"Location: {txn.get('location', '—')} &nbsp;·&nbsp; "
            f"Device: {txn.get('device', '—')}<br>"
            f"Opened: {detail.case['created_at']}"
        )
        info.setWordWrap(True)
        layout.addWidget(info)

        # Why this was flagged: the SPECIFIC rule-engine reasons (behavioral
        # pattern, unusual location, velocity, etc.), not just the model's
        # probability number above — the same explanation fraud_detector.py
        # attached to the case when it was opened (never fabricated here).
        reasons_label = QLabel("Why This Was Flagged")
        reasons_label.setObjectName("SectionTitle")
        layout.addWidget(reasons_label)

        reasons_view = QTextEdit()
        reasons_view.setReadOnly(True)
        if self._reasons:
            reasons_view.setPlainText("\n".join(f"• {r}" for r in self._reasons))
        else:
            reasons_view.setPlainText(
                "No specific rule-engine reasons were recorded for this case "
                "(it may have been opened from a customer's own fraud report)."
            )
        reasons_view.setMaximumHeight(110)
        layout.addWidget(reasons_view)

        notes_label = QLabel("Investigation Notes")
        notes_label.setObjectName("SectionTitle")
        layout.addWidget(notes_label)

        self.notes_view = QTextEdit()
        self.notes_view.setReadOnly(True)
        self._reload_notes(detail.notes)
        self.notes_view.setMaximumHeight(160)
        layout.addWidget(self.notes_view)

        button_row = QHBoxLayout()
        if session is not None and session.is_admin:
            notify_btn = QPushButton("Notify Customer")
            notify_btn.setObjectName("SecondaryButton")
            notify_btn.setToolTip(
                "Send the customer an alert containing the specific reasons above "
                "(simulated — no real SMS/email gateway; recorded as a case note)."
            )
            notify_btn.clicked.connect(self._notify_customer)
            button_row.addWidget(notify_btn)
        button_row.addStretch()
        close_btn = QPushButton("Close")
        close_btn.clicked.connect(self.accept)
        button_row.addWidget(close_btn)
        layout.addLayout(button_row)

    def _reload_notes(self, notes) -> None:
        if notes:
            text = "\n\n".join(
                f"[{n['created_at']}] {n['investigator_username']}: {n['note_text']}" for n in notes
            )
        else:
            text = "No notes yet."
        self.notes_view.setPlainText(text)

    def _notify_customer(self) -> None:
        try:
            result = inv.notify_customer(self.case_id, self.session.username, db_path=self.db_path)
        except Exception as exc:  # noqa: BLE001 - surfaced to the dialog, not swallowed (Section 36)
            QMessageBox.critical(self, "Could Not Send Alert", str(exc))
            return
        if result["channel"] == "no contact info on file":
            QMessageBox.warning(
                self, "No Contact Info On File",
                "This customer has no email or phone on file, so no alert could actually be sent. "
                "The attempt (with the flag reasons) was still recorded as a case note.",
            )
        else:
            QMessageBox.information(
                self, "Alert Sent (Simulated)",
                f"Simulated {result['channel']} alert sent to {result['destination']}.\n\n"
                f"{result['message']}",
            )
        detail = inv.get_case_detail(self.case_id, db_path=self.db_path)
        self._reload_notes(detail.notes)


class _FraudAlertsPage(QWidget):
    def __init__(self, session, db_path=None, parent=None):
        super().__init__(parent)
        self.session = session
        self.db_path = db_path
        self._build()
        self._reload()

    def _build(self) -> None:
        layout = QVBoxLayout(self)
        layout.setContentsMargins(20, 16, 20, 20)
        layout.setSpacing(12)

        header = QHBoxLayout()
        title = QLabel("Fraud Alerts")
        title.setObjectName("PageTitle")
        header.addWidget(title)
        header.addStretch()

        if self.session.is_admin:
            self.status_filter = QComboBox()
            self.status_filter.addItem("All Statuses", None)
            for status in inv.CASE_STATUSES:
                self.status_filter.addItem(status, status)
            self.status_filter.currentIndexChanged.connect(self._reload)
            header.addWidget(self.status_filter)
        else:
            self.status_filter = None

        refresh_btn = QPushButton("Refresh")
        refresh_btn.setObjectName("SecondaryButton")
        refresh_btn.clicked.connect(self._reload)
        header.addWidget(refresh_btn)
        layout.addLayout(header)

        headers = ["Customer", "Transaction", "Amount", "Probability", "Risk", "Status", "Opened", ""]
        self.table = QTableWidget(0, len(headers))
        self.table.setHorizontalHeaderLabels(headers)
        self.table.horizontalHeader().setSectionResizeMode(QHeaderView.Stretch)
        self.table.verticalHeader().setVisible(False)
        self.table.setEditTriggers(QTableWidget.NoEditTriggers)
        layout.addWidget(self.table)

    def _reload(self) -> None:
        status = self.status_filter.currentData() if self.status_filter else None
        customer_id = None if self.session.is_admin else self.session.customer_id
        cases = inv.list_cases(status=status, customer_id=customer_id, db_path=self.db_path)

        self.table.setRowCount(len(cases))
        for row, case in enumerate(cases):
            self.table.setItem(row, 0, QTableWidgetItem(case["customer_name"]))
            self.table.setItem(row, 1, QTableWidgetItem(case["transaction_id"]))
            amount = case.get("transaction_amount")
            self.table.setItem(row, 2, QTableWidgetItem(format_currency(amount) if amount is not None else "—"))
            self.table.setItem(row, 3, QTableWidgetItem(f"{case['fraud_probability'] * 100:.1f}%"))

            risk_item = QTableWidgetItem(case["risk_level"])
            if case["risk_level"] in RISK_COLORS:
                from PySide6.QtGui import QColor
                risk_item.setForeground(QColor(RISK_COLORS[case["risk_level"]]))
            self.table.setItem(row, 4, risk_item)

            self.table.setItem(row, 5, QTableWidgetItem(case["status"]))
            self.table.setItem(row, 6, QTableWidgetItem(case["created_at"]))

            view_btn = QPushButton("View")
            view_btn.setObjectName("SecondaryButton")
            view_btn.clicked.connect(lambda _, cid=case["case_id"]: self._view_case(cid))
            self.table.setCellWidget(row, 7, view_btn)

        if not cases:
            self.table.setRowCount(1)
            self.table.setSpan(0, 0, 1, 8)
            self.table.setItem(0, 0, QTableWidgetItem("No fraud alerts."))

    def _view_case(self, case_id: int) -> None:
        dialog = _CaseDetailDialog(case_id, db_path=self.db_path, parent=self)
        dialog.exec()
