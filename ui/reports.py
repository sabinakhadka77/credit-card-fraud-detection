"""
ui/reports.py

Section 32 (Report Generation, admin only). A thin screen over
src/reports/report_generator.py — every button here calls a real
generator function and points the admin at the resulting file under
reports/generated/; nothing is rendered inline as a fake preview.
"""

from __future__ import annotations

from PySide6.QtCore import QDate
from PySide6.QtWidgets import (
    QDateEdit,
    QFrame,
    QHBoxLayout,
    QLabel,
    QListWidget,
    QListWidgetItem,
    QMessageBox,
    QPushButton,
    QVBoxLayout,
    QWidget,
)

from config.settings import GENERATED_REPORTS_DIR
from src.reports import report_generator as rg
from src.utils.logging_setup import get_logger

logger = get_logger()


def create_page(session, db_path=None) -> QWidget:
    return _ReportsPage(db_path=db_path)


def _report_card(title: str, description: str, button_text: str, on_click) -> QFrame:
    card = QFrame()
    card.setObjectName("Card")
    layout = QVBoxLayout(card)
    layout.setContentsMargins(16, 14, 16, 14)

    title_label = QLabel(title)
    title_label.setObjectName("SectionTitle")
    layout.addWidget(title_label)

    desc_label = QLabel(description)
    desc_label.setWordWrap(True)
    desc_label.setStyleSheet("color: #6B7688;")
    layout.addWidget(desc_label)

    btn = QPushButton(button_text)
    btn.clicked.connect(on_click)
    layout.addWidget(btn)

    return card


class _ReportsPage(QWidget):
    def __init__(self, db_path=None, parent=None):
        super().__init__(parent)
        self.db_path = db_path
        self._build()
        self._reload_history()

    def _build(self) -> None:
        layout = QVBoxLayout(self)
        layout.setContentsMargins(20, 16, 20, 20)
        layout.setSpacing(14)

        title = QLabel("Reports")
        title.setObjectName("PageTitle")
        layout.addWidget(title)

        filters = QHBoxLayout()
        filters.addWidget(QLabel("Transaction report date range:"))
        self.date_from = QDateEdit(calendarPopup=True)
        self.date_from.setDate(QDate.currentDate().addMonths(-1))
        filters.addWidget(self.date_from)
        filters.addWidget(QLabel("to"))
        self.date_to = QDateEdit(calendarPopup=True)
        self.date_to.setDate(QDate.currentDate())
        filters.addWidget(self.date_to)
        filters.addStretch()
        layout.addLayout(filters)

        cards_row = QHBoxLayout()
        cards_row.addWidget(_report_card(
            "Transaction Report",
            "Date range, customer, transaction ID, amount, merchant, model prediction, and risk "
            "level for every matching transaction — exported as CSV.",
            "Generate CSV",
            self._generate_transaction_report,
        ))
        cards_row.addWidget(_report_card(
            "Fraud Report",
            "Total transactions, fraud count, fraud rate, high-risk count, and the full fraud "
            "case list — exported as CSV.",
            "Generate CSV",
            self._generate_fraud_report,
        ))
        cards_row.addWidget(_report_card(
            "Model Evaluation Report",
            "All trained models' accuracy/precision/recall/F1/ROC-AUC/PR-AUC, and which model was "
            "selected as best and why — exported as PDF.",
            "Generate PDF",
            self._generate_model_report,
        ))
        layout.addLayout(cards_row)

        history_label = QLabel("Generated Reports")
        history_label.setObjectName("SectionTitle")
        layout.addWidget(history_label)

        self.history_list = QListWidget()
        layout.addWidget(self.history_list)

        open_folder_btn = QPushButton("Open Reports Folder")
        open_folder_btn.setObjectName("SecondaryButton")
        open_folder_btn.clicked.connect(self._open_folder)
        layout.addWidget(open_folder_btn)

    def _reload_history(self) -> None:
        self.history_list.clear()
        if not GENERATED_REPORTS_DIR.exists():
            return
        files = sorted(GENERATED_REPORTS_DIR.glob("*"), key=lambda p: p.stat().st_mtime, reverse=True)
        for f in files[:30]:
            self.history_list.addItem(QListWidgetItem(f.name))

    def _generate_transaction_report(self) -> None:
        try:
            path = rg.generate_transaction_report_csv(
                date_from=self.date_from.date().toString("yyyy-MM-dd") + " 00:00:00",
                date_to=self.date_to.date().toString("yyyy-MM-dd") + " 23:59:59",
                db_path=self.db_path,
            )
        except Exception as exc:  # noqa: BLE001 - surfaced, not swallowed (Section 36)
            logger.exception("Transaction report generation failed.")
            QMessageBox.critical(self, "Report Failed", str(exc))
            return
        logger.info("Transaction report generated: %s", path)
        self._reload_history()
        QMessageBox.information(self, "Report Generated", f"Saved to:\n{path}")

    def _generate_fraud_report(self) -> None:
        try:
            path = rg.generate_fraud_report_csv(db_path=self.db_path)
        except Exception as exc:  # noqa: BLE001
            logger.exception("Fraud report generation failed.")
            QMessageBox.critical(self, "Report Failed", str(exc))
            return
        logger.info("Fraud report generated: %s", path)
        self._reload_history()
        QMessageBox.information(self, "Report Generated", f"Saved to:\n{path}")

    def _generate_model_report(self) -> None:
        try:
            path = rg.generate_model_evaluation_report_pdf()
        except Exception as exc:  # noqa: BLE001
            logger.exception("Model evaluation report generation failed.")
            QMessageBox.critical(self, "Report Failed", str(exc))
            return
        logger.info("Model evaluation report generated: %s", path)
        self._reload_history()
        QMessageBox.information(self, "Report Generated", f"Saved to:\n{path}")

    def _open_folder(self) -> None:
        GENERATED_REPORTS_DIR.mkdir(parents=True, exist_ok=True)
        from PySide6.QtCore import QUrl
        from PySide6.QtGui import QDesktopServices
        QDesktopServices.openUrl(QUrl.fromLocalFile(str(GENERATED_REPORTS_DIR)))
