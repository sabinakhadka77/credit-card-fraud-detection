"""
ui/dashboard.py

Section 29 (Bank Dashboard, admin) / Section 7 (Customer Dashboard,
customer). Which one is shown is decided purely by
`session.role` (Section 9) — a customer can never reach the bank-wide KPIs
or another customer's data because this module never queries anything
without the session's own customer_id when session.is_customer.

Exposes `create_page(session, db_path=None) -> QWidget`, the contract
ui/main_window.py expects from every nav page (Phase 10).
"""

from __future__ import annotations

from matplotlib.backends.backend_qtagg import FigureCanvasQTAgg
from matplotlib.figure import Figure
from PySide6.QtCore import Qt
from PySide6.QtWidgets import (
    QFrame,
    QGridLayout,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QPushButton,
    QScrollArea,
    QSizePolicy,
    QTableWidget,
    QTableWidgetItem,
    QVBoxLayout,
    QWidget,
)

from src.database import crud
from src.detection import investigation as inv
from src.utils.formatting import format_currency, mask_card_number
from ui.theme import RISK_COLORS

CHART_BG = "#FFFFFF"


def create_page(session, db_path=None) -> QWidget:
    if session.is_admin:
        return _BankDashboard(db_path=db_path)
    return _CustomerDashboard(session.customer_id, db_path=db_path)


# ---------------------------------------------------------------------------
# Small shared building blocks
# ---------------------------------------------------------------------------

def _kpi_card(label: str, value: str) -> QFrame:
    card = QFrame()
    card.setObjectName("Card")
    layout = QVBoxLayout(card)
    layout.setContentsMargins(16, 14, 16, 14)
    value_label = QLabel(value)
    value_label.setObjectName("KpiValue")
    text_label = QLabel(label.upper())
    text_label.setObjectName("KpiLabel")
    layout.addWidget(value_label)
    layout.addWidget(text_label)
    return card


def _section_title(text: str) -> QLabel:
    lbl = QLabel(text)
    lbl.setObjectName("SectionTitle")
    return lbl


def _chart_card(figure: Figure) -> QFrame:
    card = QFrame()
    card.setObjectName("Card")
    layout = QVBoxLayout(card)
    layout.setContentsMargins(10, 10, 10, 10)
    canvas = FigureCanvasQTAgg(figure)
    canvas.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Expanding)
    layout.addWidget(canvas)
    return card


def _risk_badge(risk_level: str) -> QLabel:
    lbl = QLabel(risk_level or "—")
    color = RISK_COLORS.get(risk_level, "#8A94A6")
    lbl.setStyleSheet(
        f"background-color: {color}; color: white; border-radius: 4px; padding: 2px 8px; font-weight: 600;"
    )
    lbl.setAlignment(Qt.AlignCenter)
    return lbl


# ---------------------------------------------------------------------------
# Admin — Bank Dashboard (Section 29)
# ---------------------------------------------------------------------------

class _BankDashboard(QWidget):
    def __init__(self, db_path=None, parent=None):
        super().__init__(parent)
        self.db_path = db_path
        self._build()

    def _build(self) -> None:
        # Rebuildable in place so the Refresh button can reload live data
        # without ui/main_window.py needing to know anything about charts.
        old_layout = self.layout()
        if old_layout is not None:
            while old_layout.count():
                item = old_layout.takeAt(0)
                if item.widget():
                    item.widget().deleteLater()
            QWidget().setLayout(old_layout)  # detach

        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setFrameShape(QFrame.NoFrame)

        content = QWidget()
        outer = QVBoxLayout(content)
        outer.setContentsMargins(20, 16, 20, 20)
        outer.setSpacing(16)

        header_row = QHBoxLayout()
        title = QLabel("Fraud Detection Dashboard")
        title.setObjectName("PageTitle")
        header_row.addWidget(title)
        header_row.addStretch()
        refresh_btn = QPushButton("Refresh")
        refresh_btn.setObjectName("SecondaryButton")
        refresh_btn.clicked.connect(self._build)
        header_row.addWidget(refresh_btn)
        outer.addLayout(header_row)

        outer.addLayout(self._kpi_row())
        outer.addWidget(_section_title("Transaction Volume (last 14 days)"))
        outer.addWidget(_chart_card(self._transactions_over_time_figure()))

        charts_row = QHBoxLayout()
        col1 = QVBoxLayout()
        col1.addWidget(_section_title("Transactions by Risk Level"))
        col1.addWidget(_chart_card(self._risk_distribution_figure()))
        col2 = QVBoxLayout()
        col2.addWidget(_section_title("Fraud by Transaction Type"))
        col2.addWidget(_chart_card(self._fraud_by_type_figure()))
        charts_row.addLayout(col1)
        charts_row.addLayout(col2)
        outer.addLayout(charts_row)

        outer.addWidget(_section_title("Recent Fraud Alerts"))
        outer.addWidget(self._recent_alerts_table())

        scroll.setWidget(content)

        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.addWidget(scroll)

    def _kpi_row(self) -> QGridLayout:
        db = self.db_path
        total_customers = crud.count_customers(db_path=db)
        total_transactions = crud.count_transactions(db_path=db)
        fraud_detected = crud.count_fraud_detected_transactions(db_path=db)
        rate = crud.fraud_rate(db_path=db)
        high_risk = crud.count_high_risk_transactions(db_path=db)
        pending_cases = crud.count_pending_cases(db_path=db)

        grid = QGridLayout()
        grid.setSpacing(12)
        cards = [
            ("Total Customers", str(total_customers)),
            ("Total Transactions", str(total_transactions)),
            ("Fraud Detected", str(fraud_detected)),
            ("Fraud Rate", f"{rate * 100:.2f}%"),
            ("High-Risk Transactions", str(high_risk)),
            ("Pending Cases", str(pending_cases)),
        ]
        for i, (label, value) in enumerate(cards):
            grid.addWidget(_kpi_card(label, value), 0, i)
        return grid

    def _transactions_over_time_figure(self) -> Figure:
        data = crud.transactions_per_day(days=14, db_path=self.db_path)
        days = [d["day"][5:] for d in data]  # MM-DD
        counts = [d["count"] for d in data]

        fig = Figure(figsize=(9, 2.6), facecolor=CHART_BG)
        ax = fig.add_subplot(111)
        ax.plot(days, counts, color="#1B3A6B", marker="o", linewidth=2, markersize=3)
        ax.fill_between(range(len(days)), counts, color="#1B3A6B", alpha=0.08)
        ax.set_ylabel("Transactions")
        ax.tick_params(axis="x", rotation=45, labelsize=8)
        ax.grid(axis="y", linestyle="--", alpha=0.3)
        fig.tight_layout()
        return fig

    def _risk_distribution_figure(self) -> Figure:
        dist = crud.risk_level_distribution(db_path=self.db_path)
        levels = ["LOW", "MEDIUM", "HIGH", "CRITICAL"]
        values = [dist[level] for level in levels]
        colors = [RISK_COLORS[level] for level in levels]

        fig = Figure(figsize=(4.3, 2.6), facecolor=CHART_BG)
        ax = fig.add_subplot(111)
        ax.barh(levels, values, color=colors)
        ax.set_xlabel("Transactions")
        ax.grid(axis="x", linestyle="--", alpha=0.3)
        fig.tight_layout()
        return fig

    def _fraud_by_type_figure(self) -> Figure:
        dist = crud.fraud_by_transaction_type(db_path=self.db_path)
        fig = Figure(figsize=(4.3, 2.6), facecolor=CHART_BG)
        ax = fig.add_subplot(111)
        if dist:
            ax.barh(list(dist.keys()), list(dist.values()), color="#1B3A6B")
        else:
            ax.text(0.5, 0.5, "No fraud detected yet", ha="center", va="center", color="#8A94A6")
            ax.set_xticks([])
            ax.set_yticks([])
        ax.set_xlabel("Fraud count")
        ax.grid(axis="x", linestyle="--", alpha=0.3)
        fig.tight_layout()
        return fig

    def _recent_alerts_table(self) -> QTableWidget:
        cases = inv.list_cases(db_path=self.db_path)[:10]
        headers = ["Customer", "Transaction", "Amount", "Probability", "Risk", "Status", "Opened"]
        table = QTableWidget(len(cases), len(headers))
        table.setHorizontalHeaderLabels(headers)
        table.horizontalHeader().setSectionResizeMode(QHeaderView.Stretch)
        table.verticalHeader().setVisible(False)
        table.setEditTriggers(QTableWidget.NoEditTriggers)

        for row, case in enumerate(cases):
            table.setItem(row, 0, QTableWidgetItem(case["customer_name"]))
            table.setItem(row, 1, QTableWidgetItem(case["transaction_id"]))
            amount = case.get("transaction_amount")
            table.setItem(row, 2, QTableWidgetItem(format_currency(amount) if amount is not None else "—"))
            table.setItem(row, 3, QTableWidgetItem(f"{case['fraud_probability'] * 100:.1f}%"))
            table.setCellWidget(row, 4, _risk_badge(case["risk_level"]))
            table.setItem(row, 5, QTableWidgetItem(case["status"]))
            table.setItem(row, 6, QTableWidgetItem(case["created_at"]))

        if not cases:
            table.setRowCount(1)
            table.setSpan(0, 0, 1, len(headers))
            table.setItem(0, 0, QTableWidgetItem("No fraud alerts yet."))

        table.setMinimumHeight(min(320, 40 + 34 * max(len(cases), 1)))
        return table


# ---------------------------------------------------------------------------
# Customer — Customer Dashboard (Section 7)
# ---------------------------------------------------------------------------

class _CustomerDashboard(QWidget):
    def __init__(self, customer_id: str, db_path=None, parent=None):
        super().__init__(parent)
        self.customer_id = customer_id
        self.db_path = db_path
        self._build()

    def _build(self) -> None:
        customer = crud.get_customer(self.customer_id, db_path=self.db_path)
        summary = crud.customer_account_summary(self.customer_id, db_path=self.db_path)
        cards = crud.list_cards_for_customer(self.customer_id, db_path=self.db_path)
        recent_txns = crud.list_transactions(customer_id=self.customer_id, limit=10, db_path=self.db_path)

        layout = QVBoxLayout(self)
        layout.setContentsMargins(20, 16, 20, 20)
        layout.setSpacing(16)

        name = customer["full_name"] if customer else self.customer_id
        title = QLabel(f"Welcome, {name.split()[0] if customer else name}")
        title.setObjectName("PageTitle")
        layout.addWidget(title)

        layout.addWidget(_section_title("Cards"))
        cards_row = QHBoxLayout()
        if cards:
            for c in cards:
                card_widget = QFrame()
                card_widget.setObjectName("Card")
                cl = QVBoxLayout(card_widget)
                num = QLabel(mask_card_number(c["last_four_digits"]))
                num.setStyleSheet("font-size: 15px; font-weight: 700;")
                status = QLabel(c["status"].capitalize())
                status.setStyleSheet(
                    "color: #2E7D32;" if c["status"] == "active" else "color: #C62828;"
                )
                cl.addWidget(num)
                cl.addWidget(status)
                cards_row.addWidget(card_widget)
        else:
            no_cards = QLabel("No cards on file.")
            no_cards.setStyleSheet("color: #6B7688;")
            cards_row.addWidget(no_cards)
        cards_row.addStretch()
        layout.addLayout(cards_row)

        layout.addWidget(_section_title("Account Summary"))
        kpi_row = QGridLayout()
        kpi_row.setSpacing(12)
        kpi_row.addWidget(_kpi_card("Total Transactions", str(summary["total_transactions"])), 0, 0)
        kpi_row.addWidget(_kpi_card("Total Spending", format_currency(summary["total_spending"])), 0, 1)
        kpi_row.addWidget(_kpi_card("Suspicious Transactions", str(summary["suspicious_transactions"])), 0, 2)
        layout.addLayout(kpi_row)

        layout.addWidget(_section_title("Recent Transactions"))
        headers = ["Date", "Amount", "Merchant", "Status"]
        table = QTableWidget(len(recent_txns), len(headers))
        table.setHorizontalHeaderLabels(headers)
        table.horizontalHeader().setSectionResizeMode(QHeaderView.Stretch)
        table.verticalHeader().setVisible(False)
        table.setEditTriggers(QTableWidget.NoEditTriggers)
        for row, txn in enumerate(recent_txns):
            table.setItem(row, 0, QTableWidgetItem(txn["transaction_time"]))
            table.setItem(row, 1, QTableWidgetItem(format_currency(txn["amount"])))
            table.setItem(row, 2, QTableWidgetItem(txn.get("merchant", "")))
            table.setItem(row, 3, QTableWidgetItem(txn["status"]))
        if not recent_txns:
            table.setRowCount(1)
            table.setSpan(0, 0, 1, len(headers))
            table.setItem(0, 0, QTableWidgetItem("No transactions yet."))
        layout.addWidget(table)

        layout.addStretch()
