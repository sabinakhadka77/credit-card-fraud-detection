"""
ui/transactions.py

Section 31 (filterable transaction listing) + Section 24 (manual "New
Transaction" testing form, admin only). The manual form calls
fraud_detector.process_transaction() — the SAME central engine the
Offline Simulator uses (Section 15/41) — so there is exactly one place
predictions happen.

Role handling (Section 9/30/31): a customer sees only their own
transactions because the customer filter is forced from `session`, never
from a value the UI could be tricked into changing; a customer also never
sees the "New Transaction" button.
"""

from __future__ import annotations

from datetime import date, datetime

from PySide6.QtWidgets import (
    QComboBox,
    QDateEdit,
    QDialog,
    QDialogButtonBox,
    QDoubleSpinBox,
    QFormLayout,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QLineEdit,
    QMessageBox,
    QPushButton,
    QTableWidget,
    QTableWidgetItem,
    QVBoxLayout,
    QWidget,
)

from src.database import crud
from src.detection import fraud_detector as fd
from src.utils.formatting import format_currency
from ui.theme import RISK_COLORS

MERCHANT_CATEGORIES = ["Grocery", "Electronics", "Fuel", "Dining", "Travel", "Utilities", "Other"]
TRANSACTION_TYPES = ["POS", "Online", "ATM"]
DEVICES = ["Mobile App", "POS Terminal", "Web Browser", "ATM Machine"]
PAGE_SIZE = 25


def create_page(session, db_path=None) -> QWidget:
    return _TransactionsPage(session, db_path=db_path)


def _risk_item(risk_level: str) -> QTableWidgetItem:
    item = QTableWidgetItem(risk_level or "—")
    return item


class _NewTransactionDialog(QDialog):
    """Section 24 — manual transaction entry for testing the live detection
    engine. Admin only (this dialog is only ever opened from an admin-only
    button)."""

    def __init__(self, db_path=None, parent=None):
        super().__init__(parent)
        self.db_path = db_path
        self.setWindowTitle("New Transaction")
        self.setMinimumWidth(420)

        form = QFormLayout(self)

        self.customer_combo = QComboBox()
        self.customers = crud.list_customers(status="active", db_path=db_path)
        for c in self.customers:
            self.customer_combo.addItem(f"{c['full_name']} ({c['customer_id']})", c["customer_id"])
        self.customer_combo.currentIndexChanged.connect(self._reload_cards)
        form.addRow("Customer*", self.customer_combo)

        self.card_combo = QComboBox()
        form.addRow("Card*", self.card_combo)
        self._reload_cards()

        self.amount_field = QDoubleSpinBox()
        self.amount_field.setRange(0.01, 100_000_000)
        self.amount_field.setDecimals(2)
        self.amount_field.setValue(1000)
        form.addRow("Amount (Rs.)*", self.amount_field)

        self.merchant_field = QLineEdit("Test Merchant")
        form.addRow("Merchant", self.merchant_field)

        self.category_combo = QComboBox()
        self.category_combo.addItems(MERCHANT_CATEGORIES)
        form.addRow("Merchant Category", self.category_combo)

        self.location_field = QLineEdit("Kathmandu")
        form.addRow("Location", self.location_field)

        self.type_combo = QComboBox()
        self.type_combo.addItems(TRANSACTION_TYPES)
        form.addRow("Transaction Type", self.type_combo)

        self.device_combo = QComboBox()
        self.device_combo.addItems(DEVICES)
        form.addRow("Device", self.device_combo)

        self.error_label = QLabel("")
        self.error_label.setStyleSheet("color: #C62828;")
        self.error_label.setWordWrap(True)
        form.addRow(self.error_label)

        buttons = QDialogButtonBox(QDialogButtonBox.Ok | QDialogButtonBox.Cancel)
        buttons.button(QDialogButtonBox.Ok).setText("Detect Transaction")
        buttons.accepted.connect(self._submit)
        buttons.rejected.connect(self.reject)
        form.addRow(buttons)

        self.result: fd.DetectionResult | None = None

    def _reload_cards(self) -> None:
        self.card_combo.clear()
        customer_id = self.customer_combo.currentData()
        if not customer_id:
            return
        for card in crud.list_cards_for_customer(customer_id, db_path=self.db_path):
            if card["status"] == "active":
                from src.utils.formatting import mask_card_number
                self.card_combo.addItem(mask_card_number(card["last_four_digits"]), card["card_id"])

    def _submit(self) -> None:
        if not self.customers:
            self.error_label.setText("No active customers exist. Add one from the Customers screen first.")
            return
        card_id = self.card_combo.currentData()
        if not card_id:
            self.error_label.setText("This customer has no active card. Add one from the Cards screen first.")
            return

        try:
            self.result = fd.process_transaction(
                customer_id=self.customer_combo.currentData(),
                card_id=card_id,
                amount=self.amount_field.value(),
                transaction_time=datetime.now(),
                merchant=self.merchant_field.text().strip(),
                merchant_category=self.category_combo.currentText(),
                location=self.location_field.text().strip(),
                transaction_type=self.type_combo.currentText(),
                device=self.device_combo.currentText(),
                db_path=self.db_path,
            )
        except (fd.TransactionValidationError, fd.DuplicateTransactionError, fd.FraudDetectionError) as exc:
            self.error_label.setText(str(exc))
            return

        self.accept()


class _ReportFraudDialog(QDialog):
    """Doc item 7 — "Report Unauthorized Transaction". Customer-only; the
    submitted transaction_id/username are never taken from anything the
    user could tamper with beyond what they clicked/typed here."""

    def __init__(self, transaction_id: str, username: str, db_path=None, parent=None):
        super().__init__(parent)
        self.transaction_id = transaction_id
        self.username = username
        self.db_path = db_path
        self.setWindowTitle("Report Unauthorized Transaction")
        self.setMinimumWidth(380)

        form = QFormLayout(self)
        form.addRow(QLabel(f"Transaction: {transaction_id}"))

        self.reason_combo = QComboBox()
        self.reason_combo.addItems([
            "I did not make this transaction",
            "The amount is incorrect",
            "I do not recognize this merchant",
            "My card was lost or stolen",
            "Other",
        ])
        form.addRow("Reason", self.reason_combo)

        self.detail_field = QLineEdit()
        self.detail_field.setPlaceholderText("Optional additional detail")
        form.addRow("Detail", self.detail_field)

        self.error_label = QLabel("")
        self.error_label.setStyleSheet("color: #C62828;")
        self.error_label.setWordWrap(True)
        form.addRow(self.error_label)

        buttons = QDialogButtonBox(QDialogButtonBox.Ok | QDialogButtonBox.Cancel)
        buttons.button(QDialogButtonBox.Ok).setText("Submit Report")
        buttons.accepted.connect(self._submit)
        buttons.rejected.connect(self.reject)
        form.addRow(buttons)

    def _submit(self) -> None:
        from src.detection import investigation as inv

        reason = self.reason_combo.currentText()
        detail = self.detail_field.text().strip()
        reason_text = f"{reason} \u2014 {detail}" if detail else reason
        try:
            inv.report_transaction_as_fraud(
                self.transaction_id, self.username, reason_text, db_path=self.db_path
            )
        except (inv.TransactionNotFoundError, inv.ReportNotAuthorizedError, inv.EmptyNoteError) as exc:
            self.error_label.setText(str(exc))
            return
        self.accept()


class _TransactionsPage(QWidget):
    def __init__(self, session, db_path=None, parent=None):
        super().__init__(parent)
        self.session = session
        self.db_path = db_path
        self.offset = 0
        self._build()
        self._reload()

    def _build(self) -> None:
        layout = QVBoxLayout(self)
        layout.setContentsMargins(20, 16, 20, 20)
        layout.setSpacing(12)

        header = QHBoxLayout()
        title = QLabel("Transactions")
        title.setObjectName("PageTitle")
        header.addWidget(title)
        header.addStretch()
        if self.session.is_admin:
            new_btn = QPushButton("+ New Transaction")
            new_btn.clicked.connect(self._new_transaction)
            header.addWidget(new_btn)
        layout.addLayout(header)

        filters = QHBoxLayout()

        if self.session.is_admin:
            self.customer_filter = QComboBox()
            self.customer_filter.addItem("All Customers", None)
            for c in crud.list_customers(db_path=self.db_path):
                self.customer_filter.addItem(c["full_name"], c["customer_id"])
            self.customer_filter.currentIndexChanged.connect(self._search)
            filters.addWidget(self.customer_filter)
        else:
            self.customer_filter = None

        self.date_from = QDateEdit(calendarPopup=True)
        self.date_from.setDate(date.today().replace(day=1))
        self.date_from.setSpecialValueText(" ")
        filters.addWidget(QLabel("From"))
        filters.addWidget(self.date_from)

        self.date_to = QDateEdit(calendarPopup=True)
        self.date_to.setDate(date.today())
        filters.addWidget(QLabel("To"))
        filters.addWidget(self.date_to)

        self.risk_filter = QComboBox()
        self.risk_filter.addItem("Any Risk", None)
        for level in ("LOW", "MEDIUM", "HIGH", "CRITICAL"):
            self.risk_filter.addItem(level, level)
        filters.addWidget(self.risk_filter)

        self.status_filter = QComboBox()
        self.status_filter.addItem("Any Status", None)
        for status in ("APPROVED", "REVIEW", "ALERT"):
            self.status_filter.addItem(status, status)
        filters.addWidget(self.status_filter)

        search_btn = QPushButton("Search")
        search_btn.clicked.connect(self._search)
        filters.addWidget(search_btn)

        reset_btn = QPushButton("Reset")
        reset_btn.setObjectName("SecondaryButton")
        reset_btn.clicked.connect(self._reset_filters)
        filters.addWidget(reset_btn)

        filters.addStretch()
        layout.addLayout(filters)

        headers = ["Date/Time", "Customer", "Amount", "Merchant", "Type", "Risk", "Status"]
        if self.session.is_customer:
            headers = headers + ["Report"]
        self.table = QTableWidget(0, len(headers))
        self.table.setHorizontalHeaderLabels(headers)
        self.table.horizontalHeader().setSectionResizeMode(QHeaderView.Stretch)
        self.table.verticalHeader().setVisible(False)
        self.table.setEditTriggers(QTableWidget.NoEditTriggers)
        layout.addWidget(self.table)

        pager = QHBoxLayout()
        self.prev_btn = QPushButton("◀ Previous")
        self.prev_btn.setObjectName("SecondaryButton")
        self.prev_btn.clicked.connect(self._prev_page)
        pager.addWidget(self.prev_btn)

        self.page_label = QLabel("")
        pager.addWidget(self.page_label)

        self.next_btn = QPushButton("Next ▶")
        self.next_btn.setObjectName("SecondaryButton")
        self.next_btn.clicked.connect(self._next_page)
        pager.addWidget(self.next_btn)
        pager.addStretch()
        layout.addLayout(pager)

    def _reset_filters(self) -> None:
        if self.customer_filter:
            self.customer_filter.setCurrentIndex(0)
        self.date_from.setDate(date.today().replace(day=1))
        self.date_to.setDate(date.today())
        self.risk_filter.setCurrentIndex(0)
        self.status_filter.setCurrentIndex(0)
        self.offset = 0
        self._reload()

    def _search(self) -> None:
        self.offset = 0
        self._reload()

    def _prev_page(self) -> None:
        self.offset = max(0, self.offset - PAGE_SIZE)
        self._reload()

    def _next_page(self) -> None:
        self.offset += PAGE_SIZE
        self._reload()

    def _reload(self) -> None:
        customer_id = self.session.customer_id if self.session.is_customer else (
            self.customer_filter.currentData() if self.customer_filter else None
        )

        txns = crud.list_transactions(
            customer_id=customer_id,
            date_from=self.date_from.date().toString("yyyy-MM-dd") + " 00:00:00",
            date_to=self.date_to.date().toString("yyyy-MM-dd") + " 23:59:59",
            risk_level=self.risk_filter.currentData(),
            status=self.status_filter.currentData(),
            limit=PAGE_SIZE,
            offset=self.offset,
            db_path=self.db_path,
        )

        customer_names = {}

        def _name(cid):
            if cid not in customer_names:
                cust = crud.get_customer(cid, db_path=self.db_path)
                customer_names[cid] = cust["full_name"] if cust else cid
            return customer_names[cid]

        self.table.setRowCount(len(txns))
        for row, txn in enumerate(txns):
            self.table.setItem(row, 0, QTableWidgetItem(txn["transaction_time"]))
            self.table.setItem(row, 1, QTableWidgetItem(_name(txn["customer_id"])))
            self.table.setItem(row, 2, QTableWidgetItem(format_currency(txn["amount"])))
            self.table.setItem(row, 3, QTableWidgetItem(txn.get("merchant", "")))
            self.table.setItem(row, 4, QTableWidgetItem(txn.get("transaction_type", "")))

            risk = txn.get("risk_level")
            risk_item = _risk_item(risk)
            if risk in RISK_COLORS:
                risk_item.setForeground(_qcolor(RISK_COLORS[risk]))
            self.table.setItem(row, 5, risk_item)
            self.table.setItem(row, 6, QTableWidgetItem(txn["status"]))

            if self.session.is_customer:
                if txn["status"] == "CUSTOMER_REPORTED":
                    self.table.setItem(row, 7, QTableWidgetItem("Reported"))
                else:
                    report_btn = QPushButton("Report Fraud")
                    report_btn.setObjectName("SecondaryButton")
                    report_btn.clicked.connect(
                        lambda _checked=False, txn_id=txn["transaction_id"]: self._report_fraud(txn_id)
                    )
                    self.table.setCellWidget(row, 7, report_btn)

        if not txns:
            self.table.setRowCount(1)
            self.table.setSpan(0, 0, 1, self.table.columnCount())
            self.table.setItem(0, 0, QTableWidgetItem("No transactions match these filters."))

        page_num = self.offset // PAGE_SIZE + 1
        self.page_label.setText(f"Page {page_num}  ·  showing {len(txns)} of up to {PAGE_SIZE} per page")
        self.prev_btn.setEnabled(self.offset > 0)
        self.next_btn.setEnabled(len(txns) == PAGE_SIZE)

    def _report_fraud(self, transaction_id: str) -> None:
        dialog = _ReportFraudDialog(
            transaction_id, self.session.username, db_path=self.db_path, parent=self
        )
        if dialog.exec() == QDialog.Accepted:
            QMessageBox.information(
                self, "Report Submitted",
                "Thank you \u2014 your report has been submitted and our fraud team "
                "will investigate this transaction.",
            )
            self._reload()

    def _new_transaction(self) -> None:
        dialog = _NewTransactionDialog(db_path=self.db_path, parent=self)
        if dialog.exec() == QDialog.Accepted and dialog.result:
            r = dialog.result
            reasons_block = ""
            if r.reasons:
                reasons_block = "\n\nWhy was this transaction flagged?\n" + "\n".join(
                    f"\u2713 {reason}" for reason in r.reasons
                )
            QMessageBox.information(
                self, "Transaction Processed",
                f"Transaction {r.transaction_id} processed.\n\n"
                f"Model Fraud Score: {r.fraud_probability * 100:.0f}/100\n"
                f"Risk Level: {r.risk_level}\n"
                f"Decision: {r.decision}"
                + (f"\n\nA fraud case was opened for investigation (#{r.fraud_case_id})." if r.alert_generated else "")
                + reasons_block,
            )
            self.offset = 0
            self._reload()


def _qcolor(hex_str: str):
    from PySide6.QtGui import QColor
    return QColor(hex_str)
