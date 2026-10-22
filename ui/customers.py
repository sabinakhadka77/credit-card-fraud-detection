"""
ui/customers.py

Section 30 — Customer Management (admin only; excluded from a customer's
sidebar by ui/main_window.py's NAV_ITEMS role filter, but every query here
still uses real crud calls that would work correctly regardless, since
role enforcement must not depend on the UI alone).

Two levels:
  * the LIST — search, add, and open a customer (one button per row, nothing cramped);
  * the customer's PERSONAL PAGE — profile, key figures, their transactions one at a
    time (select one to see its fraud score and the reasons it was flagged), their
    cards and fraud cases, plus edit / deactivate / create-login for that customer.
"""

from __future__ import annotations

import json

from PySide6.QtCore import Qt, Signal
from PySide6.QtGui import QColor
from PySide6.QtWidgets import (
    QComboBox,
    QDialog,
    QDialogButtonBox,
    QFormLayout,
    QFrame,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QLineEdit,
    QMessageBox,
    QPushButton,
    QStackedWidget,
    QTabWidget,
    QTableWidget,
    QTableWidgetItem,
    QVBoxLayout,
    QWidget,
)

from src.database import crud
from src.session.customer_accounts import CustomerLoginError, create_customer_login
from src.utils.security import generate_temp_password
from src.utils.formatting import format_currency, mask_card_number
from ui.theme import RISK_COLORS

TXN_PAGE_SIZE = 12


def create_page(session, db_path=None) -> QWidget:
    return _CustomersPage(session, db_path=db_path)


class _CustomerFormDialog(QDialog):
    """Add/Edit customer dialog (Section 30 fields)."""

    def __init__(self, db_path=None, customer: dict | None = None, parent=None):
        super().__init__(parent)
        self.db_path = db_path
        self.customer = customer
        self.setWindowTitle("Edit Customer" if customer else "Add Customer")
        self.setMinimumWidth(380)

        layout = QVBoxLayout(self)
        form = QFormLayout()

        self.customer_id_field = QLineEdit(customer["customer_id"] if customer else "")
        if customer:
            self.customer_id_field.setReadOnly(True)
        self.name_field = QLineEdit(customer["full_name"] if customer else "")
        self.email_field = QLineEdit(customer["email"] if customer else "")
        self.phone_field = QLineEdit(customer["phone"] if customer else "")
        self.address_field = QLineEdit(customer["address"] if customer else "")
        self.account_field = QLineEdit(customer["account_number_masked"] if customer else "")
        self.account_field.setPlaceholderText("e.g. ****3344")

        form.addRow("Customer ID*", self.customer_id_field)
        form.addRow("Full Name*", self.name_field)
        form.addRow("Email", self.email_field)
        form.addRow("Phone", self.phone_field)
        form.addRow("Address", self.address_field)
        form.addRow("Account No. (masked)", self.account_field)
        layout.addLayout(form)

        self.error_label = QLabel("")
        self.error_label.setStyleSheet("color: #C62828;")
        layout.addWidget(self.error_label)

        buttons = QDialogButtonBox(QDialogButtonBox.Save | QDialogButtonBox.Cancel)
        buttons.accepted.connect(self._save)
        buttons.rejected.connect(self.reject)
        layout.addWidget(buttons)

    def _save(self) -> None:
        customer_id = self.customer_id_field.text().strip()
        full_name = self.name_field.text().strip()

        if not customer_id or not full_name:
            self.error_label.setText("Customer ID and Full Name are required.")
            return

        if self.customer is None:
            if crud.get_customer(customer_id, db_path=self.db_path) is not None:
                self.error_label.setText(f"Customer ID '{customer_id}' already exists.")
                return
            crud.create_customer(
                customer_id=customer_id,
                full_name=full_name,
                email=self.email_field.text().strip(),
                phone=self.phone_field.text().strip(),
                address=self.address_field.text().strip(),
                account_number_masked=self.account_field.text().strip(),
                db_path=self.db_path,
            )
            self.was_new = True
        else:
            crud.update_customer(
                customer_id,
                full_name=full_name,
                email=self.email_field.text().strip(),
                phone=self.phone_field.text().strip(),
                address=self.address_field.text().strip(),
                account_number_masked=self.account_field.text().strip(),
                db_path=self.db_path,
            )
            self.was_new = False
        self.saved_customer_id = customer_id
        self.accept()


class _CreateLoginDialog(QDialog):
    """Give a customer a login. The administrator hands the temporary password over;
    the customer is forced to replace it at first login."""

    def __init__(self, customer: dict, created_by: str, db_path=None, parent=None):
        super().__init__(parent)
        self.customer = customer
        self.created_by = created_by
        self.db_path = db_path
        self.created_username: str | None = None
        self.setWindowTitle("Create Customer Login")
        self.setMinimumWidth(400)

        layout = QVBoxLayout(self)
        intro = QLabel(f"Create a login for <b>{customer['full_name']}</b> ({customer['customer_id']}).")
        intro.setWordWrap(True)
        layout.addWidget(intro)

        form = QFormLayout()
        self.username_field = QLineEdit(customer["customer_id"].lower())
        self.password_field = QLineEdit(generate_temp_password())
        form.addRow("Username", self.username_field)
        form.addRow("Temporary password", self.password_field)
        layout.addLayout(form)

        hint = QLabel(
            "Give these to the customer. They will be required to choose their own password the first "
            "time they sign in."
        )
        hint.setWordWrap(True)
        hint.setStyleSheet("color: #6B7688; font-size: 11px;")
        layout.addWidget(hint)

        self.error_label = QLabel("")
        self.error_label.setStyleSheet("color: #C62828;")
        layout.addWidget(self.error_label)

        buttons = QDialogButtonBox(QDialogButtonBox.Save | QDialogButtonBox.Cancel)
        buttons.button(QDialogButtonBox.Save).setText("Create Login")
        buttons.accepted.connect(self._save)
        buttons.rejected.connect(self.reject)
        layout.addWidget(buttons)

    def _save(self) -> None:
        try:
            create_customer_login(
                self.customer["customer_id"], self.username_field.text(), self.password_field.text(),
                created_by=self.created_by, db_path=self.db_path,
            )
        except CustomerLoginError as exc:
            self.error_label.setText(str(exc))
            return
        self.created_username = self.username_field.text().strip()
        self.accept()


def _make_table(headers: list[str]) -> QTableWidget:
    table = QTableWidget(0, len(headers))
    table.setHorizontalHeaderLabels(headers)
    table.horizontalHeader().setSectionResizeMode(QHeaderView.Stretch)
    table.verticalHeader().setVisible(False)
    table.setEditTriggers(QTableWidget.NoEditTriggers)
    table.setSelectionBehavior(QTableWidget.SelectRows)
    table.setSelectionMode(QTableWidget.SingleSelection)
    table.setAlternatingRowColors(True)
    return table


def _show_empty(table: QTableWidget, message: str) -> None:
    table.setRowCount(1)
    table.setSpan(0, 0, 1, table.columnCount())
    item = QTableWidgetItem(message)
    item.setFlags(Qt.NoItemFlags)
    table.setItem(0, 0, item)


class _StatCard(QFrame):
    def __init__(self, label: str, parent=None):
        super().__init__(parent)
        self.setObjectName("Card")
        self.setStyleSheet("QLabel { background: transparent; }")
        box = QVBoxLayout(self)
        box.setContentsMargins(14, 10, 14, 10)
        box.setSpacing(2)
        self.value_label = QLabel("—")
        self.value_label.setStyleSheet("font-size: 20px; font-weight: 700;")
        caption = QLabel(label)
        caption.setStyleSheet("color: #6B7688; font-size: 11px;")
        box.addWidget(self.value_label)
        box.addWidget(caption)

    def set_value(self, text: str) -> None:
        self.value_label.setText(text)


class _CustomerProfile(QWidget):
    """One customer's personal page (admin view)."""

    back_requested = Signal()
    changed = Signal()          # something about the customer changed -> the list should refresh

    def __init__(self, session, customer_id: str, db_path=None, parent=None):
        super().__init__(parent)
        self.session = session
        self.customer_id = customer_id
        self.db_path = db_path
        self._txn_offset = 0
        self._txns: list[dict] = []
        self._build()
        self.refresh()

    # -- layout ----------------------------------------------------------

    def _build(self) -> None:
        root = QVBoxLayout(self)
        root.setContentsMargins(20, 16, 20, 20)
        root.setSpacing(12)

        top = QHBoxLayout()
        self.back_button = QPushButton("←  All Customers")
        self.back_button.setObjectName("SecondaryButton")
        self.back_button.clicked.connect(self.back_requested.emit)
        top.addWidget(self.back_button)
        top.addStretch()
        self.edit_button = QPushButton("Edit Details")
        self.edit_button.setObjectName("SecondaryButton")
        self.edit_button.clicked.connect(self._edit)
        top.addWidget(self.edit_button)
        self.deactivate_button = QPushButton("Deactivate")
        self.deactivate_button.setObjectName("DangerButton")
        self.deactivate_button.clicked.connect(self._deactivate)
        top.addWidget(self.deactivate_button)
        root.addLayout(top)

        self.name_label = QLabel("")
        self.name_label.setObjectName("PageTitle")
        root.addWidget(self.name_label)
        self.subtitle_label = QLabel("")
        self.subtitle_label.setStyleSheet("color: #6B7688;")
        root.addWidget(self.subtitle_label)

        stats = QHBoxLayout()
        stats.setSpacing(10)
        self.stat_txns = _StatCard("Transactions")
        self.stat_spend = _StatCard("Total spending")
        self.stat_suspicious = _StatCard("High / critical risk")
        self.stat_cases = _StatCard("Open fraud cases")
        self.stat_cards = _StatCard("Cards")
        for card in (self.stat_txns, self.stat_spend, self.stat_suspicious, self.stat_cases, self.stat_cards):
            stats.addWidget(card)
        root.addLayout(stats)

        info = QFrame()
        info.setObjectName("Card")
        info.setStyleSheet("QLabel { background: transparent; }")
        info_row = QHBoxLayout(info)
        info_row.setContentsMargins(14, 10, 14, 10)
        self.contact_label = QLabel("")
        self.contact_label.setWordWrap(True)
        info_row.addWidget(self.contact_label, 3)
        login_box = QVBoxLayout()
        self.login_label = QLabel("")
        self.login_label.setWordWrap(True)
        login_box.addWidget(self.login_label)
        self.login_button = QPushButton("Create Login")
        self.login_button.clicked.connect(self._create_login)
        login_box.addWidget(self.login_button)
        info_row.addLayout(login_box, 2)
        root.addWidget(info)

        self.tabs = QTabWidget()
        self.tabs.addTab(self._build_transactions_tab(), "Transactions")
        self.tabs.addTab(self._build_cards_tab(), "Cards")
        self.tabs.addTab(self._build_cases_tab(), "Fraud Cases")
        root.addWidget(self.tabs, 1)

    def _build_transactions_tab(self) -> QWidget:
        tab = QWidget()
        layout = QVBoxLayout(tab)
        filters = QHBoxLayout()
        filters.addWidget(QLabel("Risk:"))
        self.risk_filter = QComboBox()
        self.risk_filter.addItem("All", None)
        for level in ("LOW", "MEDIUM", "HIGH", "CRITICAL"):
            self.risk_filter.addItem(level.capitalize(), level)
        self.risk_filter.currentIndexChanged.connect(self._filter_changed)
        filters.addWidget(self.risk_filter)
        filters.addStretch()
        self.prev_button = QPushButton("◀ Previous")
        self.prev_button.setObjectName("SecondaryButton")
        self.prev_button.clicked.connect(lambda: self._page(-1))
        self.next_button = QPushButton("Next ▶")
        self.next_button.setObjectName("SecondaryButton")
        self.next_button.clicked.connect(lambda: self._page(1))
        self.page_label = QLabel("")
        filters.addWidget(self.prev_button)
        filters.addWidget(self.page_label)
        filters.addWidget(self.next_button)
        layout.addLayout(filters)

        self.txn_table = _make_table(["Date / Time", "Amount", "Merchant", "Category", "Type", "Risk", "Status"])
        self.txn_table.itemSelectionChanged.connect(self._show_selected_transaction)
        layout.addWidget(self.txn_table, 3)

        self.txn_detail = QLabel("Select a transaction above to see its details and why it was (or wasn't) flagged.")
        self.txn_detail.setObjectName("Card")
        self.txn_detail.setWordWrap(True)
        self.txn_detail.setTextFormat(Qt.RichText)
        self.txn_detail.setAlignment(Qt.AlignTop | Qt.AlignLeft)
        self.txn_detail.setMinimumHeight(110)
        self.txn_detail.setStyleSheet("padding: 10px;")
        layout.addWidget(self.txn_detail, 2)
        return tab

    def _build_cards_tab(self) -> QWidget:
        tab = QWidget()
        layout = QVBoxLayout(tab)
        self.cards_table = _make_table(["Card", "Type", "Issued", "Expires", "Status"])
        layout.addWidget(self.cards_table)
        return tab

    def _build_cases_tab(self) -> QWidget:
        tab = QWidget()
        layout = QVBoxLayout(tab)
        self.cases_table = _make_table(["Case", "Transaction", "Risk", "Fraud score", "Source", "Status"])
        layout.addWidget(self.cases_table)
        return tab

    # -- data ------------------------------------------------------------

    def refresh(self) -> None:
        customer = crud.get_customer(self.customer_id, db_path=self.db_path)
        if customer is None:
            self.back_requested.emit()
            return
        self.customer = customer
        active = customer["status"] == "active"

        self.name_label.setText(customer["full_name"])
        status_html = (
            '<span style="color:#2E7D32;font-weight:600;">Active</span>' if active
            else '<span style="color:#C62828;font-weight:600;">Inactive</span>'
        )
        self.subtitle_label.setTextFormat(Qt.RichText)
        self.subtitle_label.setText(f"{customer['customer_id']}  ·  {status_html}")
        self.deactivate_button.setVisible(active)

        summary = crud.customer_account_summary(self.customer_id, db_path=self.db_path)
        cards = crud.list_cards_for_customer(self.customer_id, db_path=self.db_path)
        cases = crud.list_fraud_cases(customer_id=self.customer_id, db_path=self.db_path)
        open_cases = [c for c in cases if c["status"] in ("Pending", "Under Review")]
        self.stat_txns.set_value(str(summary["total_transactions"]))
        self.stat_spend.set_value(format_currency(summary["total_spending"]))
        self.stat_suspicious.set_value(str(summary["suspicious_transactions"] or 0))
        self.stat_cases.set_value(str(len(open_cases)))
        self.stat_cards.set_value(str(len(cards)))

        self.contact_label.setText(
            f"<b>Email</b> {customer.get('email') or '—'}<br>"
            f"<b>Phone</b> {customer.get('phone') or '—'}<br>"
            f"<b>Address</b> {customer.get('address') or '—'}<br>"
            f"<b>Account</b> {customer.get('account_number_masked') or '—'}"
        )
        self.contact_label.setTextFormat(Qt.RichText)
        self._refresh_login(active)
        self._fill_cards(cards)
        self._fill_cases(cases)
        self._load_transactions()

    def _refresh_login(self, active: bool) -> None:
        login = crud.get_user_for_customer(self.customer_id, db_path=self.db_path)
        self.login_label.setTextFormat(Qt.RichText)
        if login:
            note = "waiting for first sign-in (must set own password)" if login.get("must_change_password") else "active"
            self.login_label.setText(f"<b>Customer login</b><br>Username: <b>{login['username']}</b><br>{note}")
            self.login_button.setVisible(False)
        elif active:
            self.login_label.setText("<b>Customer login</b><br>No login yet — the customer cannot sign in.")
            self.login_button.setVisible(True)
        else:
            self.login_label.setText("<b>Customer login</b><br>None (customer is deactivated).")
            self.login_button.setVisible(False)

    def _fill_cards(self, cards: list[dict]) -> None:
        self.cards_table.clearSpans()
        if not cards:
            _show_empty(self.cards_table, "This customer has no cards.")
            return
        self.cards_table.setRowCount(len(cards))
        for row, c in enumerate(cards):
            values = [mask_card_number(c["last_four_digits"]), c["card_type"].capitalize(),
                      c.get("issue_date") or "—", c.get("expiry_date") or "—",
                      c["status"].replace("_", " ").capitalize()]
            for col, text in enumerate(values):
                self.cards_table.setItem(row, col, QTableWidgetItem(text))

    def _fill_cases(self, cases: list[dict]) -> None:
        self.cases_table.clearSpans()
        if not cases:
            _show_empty(self.cases_table, "No fraud cases for this customer.")
            return
        self.cases_table.setRowCount(len(cases))
        for row, c in enumerate(cases):
            values = [f"#{c['case_id']}", c["transaction_id"], c["risk_level"],
                      f"{c['fraud_probability'] * 100:.0f}/100",
                      "Customer reported" if c["source"] == "CUSTOMER_REPORTED" else "Detected by model",
                      c["status"]]
            for col, text in enumerate(values):
                item = QTableWidgetItem(text)
                if col == 2 and text in RISK_COLORS:
                    item.setForeground(QColor(RISK_COLORS[text]))
                self.cases_table.setItem(row, col, item)

    def _filter_changed(self) -> None:
        self._txn_offset = 0
        self._load_transactions()

    def _page(self, step: int) -> None:
        self._txn_offset = max(0, self._txn_offset + step * TXN_PAGE_SIZE)
        self._load_transactions()

    def _load_transactions(self) -> None:
        # one extra row tells us whether a next page exists
        rows = crud.list_transactions(
            customer_id=self.customer_id, risk_level=self.risk_filter.currentData(),
            limit=TXN_PAGE_SIZE + 1, offset=self._txn_offset, db_path=self.db_path,
        )
        has_next = len(rows) > TXN_PAGE_SIZE
        self._txns = rows[:TXN_PAGE_SIZE]

        self.txn_table.clearSpans()
        self.txn_table.clearSelection()
        if not self._txns:
            _show_empty(self.txn_table, "No transactions match this filter.")
        else:
            self.txn_table.setRowCount(len(self._txns))
            for row, t in enumerate(self._txns):
                risk = t.get("risk_level")
                values = [t["transaction_time"], format_currency(t["amount"]), t.get("merchant") or "—",
                          t.get("merchant_category") or "—", t.get("transaction_type") or "—",
                          risk or "—", t["status"]]
                for col, text in enumerate(values):
                    item = QTableWidgetItem(text)
                    if col == 5 and risk in RISK_COLORS:
                        item.setForeground(QColor(RISK_COLORS[risk]))
                    self.txn_table.setItem(row, col, item)
        self.page_label.setText(f"Page {self._txn_offset // TXN_PAGE_SIZE + 1}")
        self.prev_button.setEnabled(self._txn_offset > 0)
        self.next_button.setEnabled(has_next)
        self.txn_detail.setText("Select a transaction above to see its details and why it was (or wasn't) flagged.")

    def _show_selected_transaction(self) -> None:
        rows = self.txn_table.selectionModel().selectedRows()
        if not rows or rows[0].row() >= len(self._txns):
            return
        t = self._txns[rows[0].row()]
        prediction = crud.get_latest_prediction_for_transaction(t["transaction_id"], db_path=self.db_path)
        if prediction:
            try:
                reasons = json.loads(prediction.get("reasons") or "[]")
            except (TypeError, ValueError):
                reasons = []
            score = f"{prediction['fraud_probability'] * 100:.0f}/100"
            risk = prediction["risk_level"]
            why = ("<br>".join(f"✓ {r}" for r in reasons) if reasons
                   else "No specific warning signs were recorded.")
            verdict = f"<b>Fraud score</b> {score} &nbsp; <b>Risk</b> {risk}<br><b>Why:</b><br>{why}"
        else:
            verdict = "<i>This transaction has not been scored by the fraud model.</i>"
        self.txn_detail.setText(
            f"<b>{t['transaction_id']}</b> — {format_currency(t['amount'])} at {t.get('merchant') or '—'} "
            f"on {t['transaction_time']}<br>"
            f"{t.get('transaction_type') or '—'} · {t.get('device') or '—'} · {t.get('location') or '—'}"
            f"{', ' + t['country'] if t.get('country') else ''} · IP {t.get('ip_address') or '—'}<br><br>{verdict}"
        )

    # -- actions ---------------------------------------------------------

    def _edit(self) -> None:
        dialog = _CustomerFormDialog(db_path=self.db_path, customer=self.customer, parent=self)
        if dialog.exec() == QDialog.Accepted:
            crud.add_audit_log(
                self.session.username, "EDIT_CUSTOMER", "customer", dialog.saved_customer_id,
                f"Edited customer {dialog.saved_customer_id}", db_path=self.db_path,
            )
            self.refresh()
            self.changed.emit()

    def _create_login(self) -> None:
        dialog = _CreateLoginDialog(self.customer, created_by=self.session.username, db_path=self.db_path, parent=self)
        if dialog.exec() == QDialog.Accepted:
            QMessageBox.information(
                self, "Login Created",
                f"Login '{dialog.created_username}' created for {self.customer['full_name']}.\n\n"
                f"Temporary password: {dialog.password_field.text()}\n\n"
                "Pass these on now — the password is not shown again. The customer must set a new "
                "password at first sign-in.",
            )
            self.refresh()
            self.changed.emit()

    def _deactivate(self) -> None:
        confirm = QMessageBox.question(
            self, "Deactivate Customer",
            f"Deactivate customer '{self.customer_id}'? Their login (if any) will no longer work.",
        )
        if confirm == QMessageBox.Yes:
            crud.deactivate_customer(self.customer_id, db_path=self.db_path)
            crud.add_audit_log(
                self.session.username, "DEACTIVATE_CUSTOMER", "customer", self.customer_id,
                f"Deactivated customer {self.customer_id}", db_path=self.db_path,
            )
            self.refresh()
            self.changed.emit()


class _CustomersPage(QWidget):
    def __init__(self, session, db_path=None, parent=None):
        super().__init__(parent)
        self.session = session
        self.db_path = db_path
        self.profile: _CustomerProfile | None = None
        self._customers: list[dict] = []

        outer = QVBoxLayout(self)
        outer.setContentsMargins(0, 0, 0, 0)
        self.stack = QStackedWidget()
        outer.addWidget(self.stack)
        self.stack.addWidget(self._build_list())
        self._reload()

    def _build_list(self) -> QWidget:
        page = QWidget()
        layout = QVBoxLayout(page)
        layout.setContentsMargins(20, 16, 20, 20)
        layout.setSpacing(12)

        header = QHBoxLayout()
        title = QLabel("Customers")
        title.setObjectName("PageTitle")
        header.addWidget(title)
        header.addStretch()
        self.search_field = QLineEdit()
        self.search_field.setPlaceholderText("Search name, ID, email, phone…")
        self.search_field.setFixedWidth(260)
        self.search_field.textChanged.connect(self._reload)
        header.addWidget(self.search_field)
        add_btn = QPushButton("+ Add Customer")
        add_btn.clicked.connect(self._add_customer)
        header.addWidget(add_btn)
        layout.addLayout(header)

        hint = QLabel("Open a customer to see their personal page: transactions, cards, fraud cases and login.")
        hint.setStyleSheet("color: #6B7688; font-size: 11px;")
        layout.addWidget(hint)

        headers = ["Customer", "Customer ID", "Email", "Phone", "Cards", "Txns", "Fraud cases", "Login", "Status", ""]
        self.table = _make_table(headers)
        header_view = self.table.horizontalHeader()
        header_view.setSectionResizeMode(9, QHeaderView.Fixed)
        self.table.setColumnWidth(9, 96)
        for narrow in (4, 5, 6):
            header_view.setSectionResizeMode(narrow, QHeaderView.ResizeToContents)
        self.table.cellDoubleClicked.connect(lambda row, _col: self._open_row(row))
        layout.addWidget(self.table)
        return page

    def _reload(self) -> None:
        query = self.search_field.text().strip()
        self._customers = (
            crud.search_customers(query, db_path=self.db_path) if query else crud.list_customers(db_path=self.db_path)
        )
        self.table.clearSpans()      # a leftover "No customers found" span would swallow row 0
        self.table.setRowCount(0)
        if not self._customers:
            _show_empty(self.table, "No customers found.")
            return

        self.table.setRowCount(len(self._customers))
        for row, c in enumerate(self._customers):
            cid = c["customer_id"]
            summary = crud.customer_account_summary(cid, db_path=self.db_path)
            cards = crud.list_cards_for_customer(cid, db_path=self.db_path)
            cases = crud.list_fraud_cases(customer_id=cid, db_path=self.db_path)
            login = crud.get_user_for_customer(cid, db_path=self.db_path)

            values = [c["full_name"], cid, c["email"] or "—", c["phone"] or "—", str(len(cards)),
                      str(summary["total_transactions"]), str(len(cases)),
                      login["username"] if login else "—"]
            for col, text in enumerate(values):
                self.table.setItem(row, col, QTableWidgetItem(text))
            status_item = QTableWidgetItem(c["status"].capitalize())
            status_item.setForeground(Qt.darkGreen if c["status"] == "active" else Qt.darkRed)
            self.table.setItem(row, 8, status_item)

            open_btn = QPushButton("Open ›")
            open_btn.setObjectName("SecondaryButton")
            open_btn.clicked.connect(lambda _checked=False, customer_id=cid: self.open_customer(customer_id))
            self.table.setCellWidget(row, 9, open_btn)
            self.table.setRowHeight(row, 38)

    def _open_row(self, row: int) -> None:
        if 0 <= row < len(self._customers):
            self.open_customer(self._customers[row]["customer_id"])

    def open_customer(self, customer_id: str) -> None:
        self._close_profile()
        self.profile = _CustomerProfile(self.session, customer_id, db_path=self.db_path)
        self.profile.back_requested.connect(self.show_list)
        self.profile.changed.connect(self._reload)
        self.stack.addWidget(self.profile)
        self.stack.setCurrentWidget(self.profile)

    def show_list(self) -> None:
        self.stack.setCurrentIndex(0)
        self._close_profile()
        self._reload()

    def _close_profile(self) -> None:
        if self.profile is not None:
            self.stack.removeWidget(self.profile)
            self.profile.deleteLater()
            self.profile = None

    def _add_customer(self) -> None:
        dialog = _CustomerFormDialog(db_path=self.db_path, parent=self)
        if dialog.exec() == QDialog.Accepted:
            crud.add_audit_log(
                self.session.username, "ADD_CUSTOMER", "customer", dialog.saved_customer_id,
                f"Added customer {dialog.saved_customer_id}", db_path=self.db_path,
            )
            self._reload()
            self.open_customer(dialog.saved_customer_id)     # straight to their page (create login, etc.)
