"""
ui/cards.py

Section 8 (Card Management, admin-only). Cards are always shown masked
(**** **** **** 1234) — never a full PAN, since only the last four digits
are ever stored (Section 8/35). Customers see their own cards on the
Customer Dashboard (ui/dashboard.py) instead of a separate screen.
"""

from __future__ import annotations

from PySide6.QtWidgets import (
    QComboBox,
    QDialog,
    QDialogButtonBox,
    QFormLayout,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QLineEdit,
    QPushButton,
    QTableWidget,
    QTableWidgetItem,
    QVBoxLayout,
    QWidget,
)

from src.database import crud
from src.utils.formatting import mask_card_number

CARD_TYPES = ["Visa Debit", "Visa Credit", "Mastercard Debit", "Mastercard Credit", "UnionPay Debit"]


def create_page(session, db_path=None) -> QWidget:
    return _CardsPage(session, db_path=db_path)


def _generate_card_id(db_path) -> str:
    existing = set()
    for c in crud.list_customers(db_path=db_path):
        existing.update(card["card_id"] for card in crud.list_cards_for_customer(c["customer_id"], db_path=db_path))
    n = len(existing) + 1
    while f"CARD{n:04d}" in existing:
        n += 1
    return f"CARD{n:04d}"


class _AddCardDialog(QDialog):
    def __init__(self, db_path=None, parent=None):
        super().__init__(parent)
        self.db_path = db_path
        self.setWindowTitle("Add Card")
        self.setMinimumWidth(360)

        form = QFormLayout(self)

        self.customer_combo = QComboBox()
        self.customers = crud.list_customers(status="active", db_path=db_path)
        for c in self.customers:
            self.customer_combo.addItem(f"{c['full_name']} ({c['customer_id']})", c["customer_id"])
        form.addRow("Customer*", self.customer_combo)

        self.last4_field = QLineEdit()
        self.last4_field.setMaxLength(4)
        self.last4_field.setPlaceholderText("e.g. 4521")
        form.addRow("Last 4 Digits*", self.last4_field)

        self.card_type_combo = QComboBox()
        self.card_type_combo.addItems(CARD_TYPES)
        form.addRow("Card Type*", self.card_type_combo)

        self.error_label = QLabel("")
        self.error_label.setStyleSheet("color: #C62828;")
        form.addRow(self.error_label)

        buttons = QDialogButtonBox(QDialogButtonBox.Save | QDialogButtonBox.Cancel)
        buttons.accepted.connect(self._save)
        buttons.rejected.connect(self.reject)
        form.addRow(buttons)

    def _save(self) -> None:
        last4 = self.last4_field.text().strip()
        if not (last4.isdigit() and len(last4) == 4):
            self.error_label.setText("Enter exactly 4 digits.")
            return
        if not self.customers:
            self.error_label.setText("No active customers to assign a card to.")
            return

        customer_id = self.customer_combo.currentData()
        card_id = _generate_card_id(self.db_path)
        import datetime
        issue = datetime.date.today().isoformat()
        expiry = datetime.date.today().replace(year=datetime.date.today().year + 4).isoformat()

        crud.create_card(
            card_id=card_id,
            customer_id=customer_id,
            last_four_digits=last4,
            card_type=self.card_type_combo.currentText(),
            issue_date=issue,
            expiry_date=expiry,
            db_path=self.db_path,
        )
        self.saved_card_id = card_id
        self.accept()


class _CardsPage(QWidget):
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
        title = QLabel("Cards")
        title.setObjectName("PageTitle")
        header.addWidget(title)
        header.addStretch()

        self.status_filter = QComboBox()
        self.status_filter.addItems(["All Statuses", "active", "blocked", "expired"])
        self.status_filter.currentIndexChanged.connect(self._reload)
        header.addWidget(self.status_filter)

        add_btn = QPushButton("+ Add Card")
        add_btn.clicked.connect(self._add_card)
        header.addWidget(add_btn)
        layout.addLayout(header)

        headers = ["Card Number", "Customer", "Type", "Expiry", "Status", ""]
        self.table = QTableWidget(0, len(headers))
        self.table.setHorizontalHeaderLabels(headers)
        self.table.horizontalHeader().setSectionResizeMode(QHeaderView.Stretch)
        self.table.verticalHeader().setVisible(False)
        self.table.setEditTriggers(QTableWidget.NoEditTriggers)
        layout.addWidget(self.table)

    def _reload(self) -> None:
        status = self.status_filter.currentText()
        status = None if status == "All Statuses" else status
        cards = crud.list_all_cards(status=status, db_path=self.db_path)

        self.table.setRowCount(len(cards))
        for row, card in enumerate(cards):
            self.table.setItem(row, 0, QTableWidgetItem(mask_card_number(card["last_four_digits"])))
            self.table.setItem(row, 1, QTableWidgetItem(card["customer_name"]))
            self.table.setItem(row, 2, QTableWidgetItem(card["card_type"]))
            self.table.setItem(row, 3, QTableWidgetItem(card.get("expiry_date") or "—"))
            self.table.setItem(row, 4, QTableWidgetItem(card["status"].capitalize()))

            actions = QWidget()
            actions_layout = QHBoxLayout(actions)
            actions_layout.setContentsMargins(0, 0, 0, 0)
            if card["status"] == "active":
                block_btn = QPushButton("Block")
                block_btn.setObjectName("DangerButton")
                block_btn.clicked.connect(lambda _, cid=card["card_id"]: self._set_status(cid, "blocked"))
                actions_layout.addWidget(block_btn)
            elif card["status"] == "blocked":
                unblock_btn = QPushButton("Unblock")
                unblock_btn.setObjectName("SecondaryButton")
                unblock_btn.clicked.connect(lambda _, cid=card["card_id"]: self._set_status(cid, "active"))
                actions_layout.addWidget(unblock_btn)
            self.table.setCellWidget(row, 5, actions)

        if not cards:
            self.table.setRowCount(1)
            self.table.setSpan(0, 0, 1, 6)
            self.table.setItem(0, 0, QTableWidgetItem("No cards found."))

    def _add_card(self) -> None:
        dialog = _AddCardDialog(db_path=self.db_path, parent=self)
        if dialog.exec() == QDialog.Accepted:
            crud.add_audit_log(
                self.session.username, "ADD_CARD", "card", dialog.saved_card_id,
                f"Added card {dialog.saved_card_id}", db_path=self.db_path,
            )
            self._reload()

    def _set_status(self, card_id: str, status: str) -> None:
        crud.update_card_status(card_id, status, db_path=self.db_path)
        action = "BLOCK_CARD" if status == "blocked" else "UNBLOCK_CARD"
        crud.add_audit_log(
            self.session.username, action, "card", card_id,
            f"Card {card_id} set to {status}", db_path=self.db_path,
        )
        self._reload()
