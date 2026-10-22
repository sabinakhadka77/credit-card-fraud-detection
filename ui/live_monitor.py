"""
ui/live_monitor.py

Section 21 (Live Transaction Monitor) + Section 22/22A (Offline Transaction
Simulator controls) + Section 39 (sample-data verification panel).

This screen is the GUI face of src/detection/simulator_worker.py
(Phase 8): Start/Pause/Stop drive a QThread, and every UI update here
happens through queued Qt signals emitted from that thread — this widget
itself never touches the database from a worker thread, only from slots
that Qt marshals onto the GUI thread (Section 22A).
"""

from __future__ import annotations

from PySide6.QtWidgets import (
    QComboBox,
    QFrame,
    QGridLayout,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QListWidget,
    QListWidgetItem,
    QMessageBox,
    QPushButton,
    QTableWidget,
    QTableWidgetItem,
    QVBoxLayout,
    QWidget,
)

from config.settings import ALLOWED_SIMULATION_INTERVALS, DEMO_TRANSACTIONS_PATH
from src.database import crud
from src.detection import transaction_monitor as tm
from src.detection.simulator_worker import SimulatorWorker
from src.utils.formatting import format_currency
from src.utils.logging_setup import get_logger
from ui.theme import RISK_COLORS

MAX_LIVE_ROWS = 200

logger = get_logger()


def create_page(session, db_path=None) -> QWidget:
    return _LiveMonitorPage(db_path=db_path)


def _kpi_card(label: str, value: str) -> QFrame:
    card = QFrame()
    card.setObjectName("Card")
    layout = QVBoxLayout(card)
    layout.setContentsMargins(14, 10, 14, 10)
    value_label = QLabel(value)
    value_label.setObjectName("KpiValue")
    text_label = QLabel(label.upper())
    text_label.setObjectName("KpiLabel")
    layout.addWidget(value_label)
    layout.addWidget(text_label)
    return card


class _LiveMonitorPage(QWidget):
    def __init__(self, db_path=None, parent=None):
        super().__init__(parent)
        self.db_path = db_path
        self.worker: SimulatorWorker | None = None
        self._build()
        self._reload_stats()
        self._reload_recent_feed()

    # ------------------------------------------------------------------
    def _build(self) -> None:
        layout = QVBoxLayout(self)
        layout.setContentsMargins(20, 16, 20, 20)
        layout.setSpacing(14)

        title = QLabel("Live Transaction Monitor")
        title.setObjectName("PageTitle")
        layout.addWidget(title)

        # --- Dataset <-> database sync banner ---------------------------
        # Section 39: the sample CSV and the customers/cards tables only
        # stay in sync if they were generated together. A fresh database
        # that hasn't had demo data generated yet (or one whose customers
        # were reset independently of the CSV) will otherwise fail EVERY
        # single row with a cryptic "No card found" message per row. Check
        # this up front and offer one clear fix instead.
        self.sync_banner = QFrame()
        self.sync_banner.setObjectName("Card")
        self.sync_banner.setStyleSheet("background-color: #FFF4E5; border: 1px solid #F0B429;")
        banner_layout = QHBoxLayout(self.sync_banner)
        self.sync_banner_label = QLabel("")
        self.sync_banner_label.setWordWrap(True)
        banner_layout.addWidget(self.sync_banner_label, stretch=1)
        self.sync_fix_btn = QPushButton("Generate Demo Data Now")
        self.sync_fix_btn.clicked.connect(self._fix_dataset_sync)
        banner_layout.addWidget(self.sync_fix_btn)
        self.sync_banner.setVisible(False)
        layout.addWidget(self.sync_banner)

        # --- Section 39 stats row ---------------------------------------
        self.stats_row = QGridLayout()
        self.stats_row.setSpacing(10)
        self._stat_cards: dict[str, QFrame] = {}
        for key, label in [
            ("sample_loaded", "Loaded"), ("legitimate", "Legitimate"), ("fraud", "Fraud (ground truth)"),
            ("processed", "Processed"), ("remaining", "Remaining"), ("detected_high_risk", "Detected High Risk"),
        ]:
            card = _kpi_card(label, "0")
            self._stat_cards[key] = card
            self.stats_row.addWidget(card, 0, len(self._stat_cards) - 1)
        layout.addLayout(self.stats_row)

        # --- Ground truth vs. model prediction (doc: these are two
        # different things — what the dataset says happened vs. what the
        # model believes). Only meaningful once at least one row has been
        # processed, so this row starts hidden. -------------------------
        eval_label = QLabel("Model Evaluation vs. Ground Truth (processed transactions)")
        eval_label.setObjectName("SectionTitle")
        self.eval_section_label = eval_label
        layout.addWidget(eval_label)

        self.eval_row = QGridLayout()
        self.eval_row.setSpacing(10)
        self._eval_cards: dict[str, QFrame] = {}
        for key, label in [
            ("predicted_fraud", "Predicted Fraud"), ("true_positives", "True Positives"),
            ("false_positives", "False Positives"), ("false_negatives", "False Negatives"),
        ]:
            card = _kpi_card(label, "0")
            self._eval_cards[key] = card
            self.eval_row.addWidget(card, 0, len(self._eval_cards) - 1)
        layout.addLayout(self.eval_row)

        # --- Controls -----------------------------------------------------
        controls = QHBoxLayout()
        controls.addWidget(QLabel("Interval:"))
        self.interval_combo = QComboBox()
        for secs in ALLOWED_SIMULATION_INTERVALS:
            self.interval_combo.addItem(f"{secs} second{'s' if secs != 1 else ''}", secs)
        default_interval = int(crud.get_setting("simulation_interval_seconds", "2", db_path=self.db_path))
        idx = self.interval_combo.findData(default_interval)
        if idx >= 0:
            self.interval_combo.setCurrentIndex(idx)
        controls.addWidget(self.interval_combo)

        self.start_btn = QPushButton("▶ Start Simulation")
        self.start_btn.clicked.connect(self._start)
        controls.addWidget(self.start_btn)

        self.pause_btn = QPushButton("⏸ Pause")
        self.pause_btn.setObjectName("SecondaryButton")
        self.pause_btn.clicked.connect(self._toggle_pause)
        self.pause_btn.setEnabled(False)
        controls.addWidget(self.pause_btn)

        self.stop_btn = QPushButton("⏹ Stop")
        self.stop_btn.setObjectName("DangerButton")
        self.stop_btn.clicked.connect(self._stop)
        self.stop_btn.setEnabled(False)
        controls.addWidget(self.stop_btn)

        self.status_label = QLabel("Stopped")
        self.status_label.setStyleSheet("font-weight: 600; color: #6B7688; margin-left: 8px;")
        controls.addWidget(self.status_label)
        controls.addStretch()
        layout.addLayout(controls)

        # --- Live table -----------------------------------------------------
        headers = ["Time", "Customer", "Amount", "Risk", "Status"]
        self.table = QTableWidget(0, len(headers))
        self.table.setHorizontalHeaderLabels(headers)
        self.table.horizontalHeader().setSectionResizeMode(QHeaderView.Stretch)
        self.table.verticalHeader().setVisible(False)
        self.table.setEditTriggers(QTableWidget.NoEditTriggers)
        layout.addWidget(self.table, stretch=2)

        # --- Activity log (skipped/failed rows) ------------------------
        log_label = QLabel("Activity Log")
        log_label.setObjectName("SectionTitle")
        layout.addWidget(log_label)
        self.log_list = QListWidget()
        self.log_list.setMaximumHeight(110)
        layout.addWidget(self.log_list)

    # ------------------------------------------------------------------
    def _reload_stats(self) -> None:
        self._check_dataset_sync()
        try:
            stats = tm.demo_simulation_stats(csv_path=DEMO_TRANSACTIONS_PATH, db_path=self.db_path)
        except FileNotFoundError:
            self._log("Sample data file not found. Run scripts/generate_demo_data.py first.")
            return
        values = {
            "sample_loaded": stats.sample_loaded, "legitimate": stats.legitimate, "fraud": stats.fraud,
            "processed": stats.processed, "remaining": stats.remaining, "detected_high_risk": stats.detected_high_risk,
        }
        for key, card in self._stat_cards.items():
            card.findChild(QLabel, "KpiValue").setText(str(values[key]))

        eval_values = {
            "predicted_fraud": stats.predicted_fraud, "true_positives": stats.true_positives,
            "false_positives": stats.false_positives, "false_negatives": stats.false_negatives,
        }
        for key, card in self._eval_cards.items():
            card.findChild(QLabel, "KpiValue").setText(str(eval_values[key]))
        # Not meaningful until at least one row has actually been predicted.
        has_processed = stats.processed > 0
        self.eval_section_label.setVisible(has_processed)
        for card in self._eval_cards.values():
            card.setVisible(has_processed)

    def _check_dataset_sync(self) -> None:
        try:
            status = tm.check_dataset_sync(csv_path=DEMO_TRANSACTIONS_PATH, db_path=self.db_path)
        except FileNotFoundError:
            self.sync_banner.setVisible(False)
            return

        if status.is_synced:
            self.sync_banner.setVisible(False)
            return

        if status.is_completely_out_of_sync:
            self.sync_banner_label.setText(
                "No customers/cards found matching the sample transaction data — none of the "
                f"{status.total_rows} sample transactions can be processed yet. This happens on a "
                "fresh database that hasn't had demo data generated. Click the button to generate "
                "matching customers, cards, and transactions together."
            )
        else:
            self.sync_banner_label.setText(
                f"{status.invalid_rows} of {status.total_rows} sample transactions reference a "
                "customer/card that doesn't exist in the current database (likely edited or reset "
                "independently of the sample data). Regenerating demo data will make them consistent again."
            )
        self.sync_banner.setVisible(True)

    def _fix_dataset_sync(self) -> None:
        confirm = QMessageBox.question(
            self, "Generate Demo Data",
            "This will (re)generate the demo customers, cards, and sample transactions together so "
            "they're consistent, clearing any previously generated demo data first. Continue?",
        )
        if confirm != QMessageBox.Yes:
            return

        from scripts.generate_demo_data import run as regenerate_demo_data
        try:
            result = regenerate_demo_data(reset=True, db_path=self.db_path)
        except Exception as exc:  # noqa: BLE001 - surfaced to the admin, not swallowed
            logger.exception("Generate Demo Data (from Live Monitor) failed.")
            QMessageBox.critical(self, "Generation Failed", str(exc))
            return

        logger.info(
            "Demo data generated from Live Monitor: %s customers, %s cards, %s transactions.",
            result["customers"], result["cards"], result["transactions"],
        )
        self._log(
            f"Generated {result['customers']} customers, {result['cards']} cards, and "
            f"{result['transactions']} sample transactions."
        )
        self._reload_stats()
        self._reload_recent_feed()

    def _reload_recent_feed(self) -> None:
        feed = tm.recent_transactions_feed(limit=MAX_LIVE_ROWS, db_path=self.db_path)
        self.table.setRowCount(len(feed))
        for row, item in enumerate(feed):
            self.table.setItem(row, 0, QTableWidgetItem(item.time))
            self.table.setItem(row, 1, QTableWidgetItem(item.customer_name))
            self.table.setItem(row, 2, QTableWidgetItem(item.amount_display))
            risk_item = QTableWidgetItem(item.risk_level or "—")
            if item.risk_level in RISK_COLORS:
                from PySide6.QtGui import QColor
                risk_item.setForeground(QColor(RISK_COLORS[item.risk_level]))
            self.table.setItem(row, 3, risk_item)
            self.table.setItem(row, 4, QTableWidgetItem(item.status))

    def _log(self, text: str) -> None:
        self.log_list.insertItem(0, QListWidgetItem(text))
        while self.log_list.count() > 100:
            self.log_list.takeItem(self.log_list.count() - 1)

    # ------------------------------------------------------------------
    def _start(self) -> None:
        try:
            status = tm.check_dataset_sync(csv_path=DEMO_TRANSACTIONS_PATH, db_path=self.db_path)
        except FileNotFoundError:
            status = None
        if status is not None and status.is_completely_out_of_sync:
            QMessageBox.warning(
                self, "Demo Data Not Ready",
                "None of the sample transactions match any customer/card in the database yet. "
                "Click \"Generate Demo Data Now\" above before starting the simulation.",
            )
            return

        interval = self.interval_combo.currentData()
        self.worker = SimulatorWorker(interval_seconds=interval, db_path=self.db_path)
        self.worker.transaction_processed.connect(self._on_transaction_processed)
        self.worker.row_skipped.connect(self._on_row_skipped)
        self.worker.row_failed.connect(self._on_row_failed)
        self.worker.status_changed.connect(self._on_status_changed)
        self.worker.finished_run.connect(self._on_finished)
        self.worker.start()

        self.start_btn.setEnabled(False)
        self.pause_btn.setEnabled(True)
        self.pause_btn.setText("⏸ Pause")
        self.stop_btn.setEnabled(True)
        self.interval_combo.setEnabled(False)
        self._log("Simulation started.")

    def _toggle_pause(self) -> None:
        if self.worker is None:
            return
        if self.pause_btn.text().startswith("⏸"):
            self.worker.pause()
            self.pause_btn.setText("▶ Resume")
        else:
            self.worker.resume()
            self.pause_btn.setText("⏸ Pause")

    def _stop(self) -> None:
        if self.worker is not None:
            self.worker.stop()
            self._log("Stop requested…")
        self.stop_btn.setEnabled(False)

    def _on_status_changed(self, status: str) -> None:
        self.status_label.setText(status.title())

    def _on_transaction_processed(self, row_index: int, total_rows: int, payload) -> None:
        self.table.insertRow(0)
        self.table.setItem(0, 0, QTableWidgetItem(payload.transaction_time))
        self.table.setItem(0, 1, QTableWidgetItem(payload.customer_name))
        self.table.setItem(0, 2, QTableWidgetItem(format_currency(payload.amount)))
        risk_item = QTableWidgetItem(payload.risk_level)
        if payload.risk_level in RISK_COLORS:
            from PySide6.QtGui import QColor
            risk_item.setForeground(QColor(RISK_COLORS[payload.risk_level]))
        self.table.setItem(0, 3, risk_item)
        self.table.setItem(0, 4, QTableWidgetItem(payload.decision))
        while self.table.rowCount() > MAX_LIVE_ROWS:
            self.table.removeRow(self.table.rowCount() - 1)

        if payload.alert_generated:
            self._log(f"⚠ FRAUD ALERT — {payload.transaction_id} ({payload.customer_name}, {payload.risk_level})")

        self._reload_stats()

    def _on_row_skipped(self, row_index: int, total_rows: int, txn_id: str, reason: str) -> None:
        self._log(f"Skipped {txn_id}: {reason}")

    def _on_row_failed(self, row_index: int, total_rows: int, txn_id: str, message: str) -> None:
        self._log(f"Failed {txn_id or '(load)'}: {message}")

    def _on_finished(self, processed_count: int) -> None:
        self._log(f"Simulation finished — {processed_count} new transaction(s) processed this run.")
        self.start_btn.setEnabled(True)
        self.pause_btn.setEnabled(False)
        self.stop_btn.setEnabled(False)
        self.interval_combo.setEnabled(True)
        self._reload_stats()

    # ------------------------------------------------------------------
    def cleanup(self) -> None:
        """Called by ui/main_window.py before this window closes (Section
        22A) — stop the worker thread cleanly instead of letting Qt
        destroy it while still running."""
        if self.worker is not None and self.worker.isRunning():
            self.worker.stop()
            self.worker.wait(3000)
