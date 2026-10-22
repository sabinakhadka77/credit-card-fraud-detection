"""
src/detection/simulator_worker.py

Phase 8 — the Offline Transaction Simulator (Section 22), running on a
QThread so the GUI never freezes (Section 22A).

    data/sample/demo_transactions.csv
              |
    one row at a time, every N seconds
              |
    src.detection.fraud_detector.process_transaction()   (the SAME central
    engine the manual "New Transaction" form and Live Monitor use — Section
    15/41/49)
              |
    Qt signal back to the main/GUI thread with the result

Design notes (Section 22A):
  * SimulatorWorker is a QThread. All fraud-detection work (which includes
    SQLite writes) happens inside run(), i.e. on the worker thread — never
    on the GUI thread.
  * Every DB call goes through src.database.crud, which opens a brand new
    sqlite3 connection per call (src/database/connection.py). That is what
    makes it safe to call crud/fraud_detector from this thread while the
    GUI thread is simultaneously reading the database to refresh a table —
    there is no shared connection object to race on.
  * The worker NEVER touches a QWidget directly. It only emits signals;
    connecting those signals to widget-update slots is the GUI layer's job
    (Phase 10). When the receiving slot is a bound method of a QObject
    that lives on the GUI thread (the normal case for a widget), Qt's
    AutoConnection automatically becomes a queued connection and marshals
    the call onto the GUI thread for you -- the GUI layer must connect to
    such a method (not a bare function) to get this for free.
  * Pause/stop are cooperative: the loop sleeps in small increments and
    checks the flags between/within each interval so Pause/Stop react
    within ~100ms instead of waiting out the full interval.

Section 22B: the transaction_time written to the database is the
wall-clock time the simulator actually processed the row (datetime.now()),
so the Live Monitor / dashboard look like a believable real-time feed. The
original CSV timestamp is preserved separately as source_time.

Section 39: because each row keeps its CSV transaction_id, a row that has
already been written to the transactions table (from a previous run) is
skipped rather than re-processed — that's what makes "Processed / Remaining"
persist correctly across pause/resume, and what "Reset Demo Data" (Section
33A) needs to clear before a clean re-run.
"""

from __future__ import annotations

import threading
import time
from dataclasses import dataclass
from datetime import datetime
from typing import Optional

import pandas as pd
from PySide6.QtCore import QThread, Signal

from config.settings import ALLOWED_SIMULATION_INTERVALS, DEMO_TRANSACTIONS_PATH
from src.database import crud
from src.detection import fraud_detector as fd
from src.detection.risk_classifier import get_risk_thresholds
from src.utils.logging_setup import get_logger

logger = get_logger()

_STOP_CHECK_INTERVAL = 0.1  # seconds; how finely we slice the wait so Pause/Stop feel instant


@dataclass
class SimulatedTransactionResult:
    """Payload emitted on `transaction_processed` for one CSV row."""
    row_index: int
    total_rows: int
    transaction_id: str
    customer_name: str
    amount: float
    transaction_time: str
    risk_level: str
    decision: str
    fraud_probability: float
    alert_generated: bool
    skipped: bool = False
    skip_reason: Optional[str] = None


class SimulatorWorker(QThread):
    """Offline Transaction Simulator (Section 22), one CSV row per tick.

    Usage (from the GUI thread):

        worker = SimulatorWorker(interval_seconds=2)
        worker.transaction_processed.connect(on_txn)   # queued across threads
        worker.row_skipped.connect(on_skip)
        worker.row_failed.connect(on_error)
        worker.finished_run.connect(on_done)
        worker.start()          # QThread.start() -> run() on a new thread
        worker.pause()
        worker.resume()
        worker.stop()           # cooperative; returns once run() exits
    """

    # (row_index, total_rows, SimulatedTransactionResult)
    transaction_processed = Signal(int, int, object)
    # (row_index, total_rows, transaction_id, reason) — row already processed
    # in a previous run, or failed validation; simulation keeps going.
    row_skipped = Signal(int, int, str, str)
    row_failed = Signal(int, int, str, str)
    finished_run = Signal(int)  # total rows actually processed (predicted) this run
    status_changed = Signal(str)  # "RUNNING" | "PAUSED" | "STOPPED"

    def __init__(
        self,
        interval_seconds: int = 2,
        csv_path=DEMO_TRANSACTIONS_PATH,
        db_path=None,
        parent=None,
    ):
        super().__init__(parent)
        if interval_seconds not in ALLOWED_SIMULATION_INTERVALS:
            raise ValueError(
                f"interval_seconds must be one of {ALLOWED_SIMULATION_INTERVALS}, "
                f"got {interval_seconds}."
            )
        self.interval_seconds = interval_seconds
        self.csv_path = csv_path
        self.db_path = db_path

        self._pause_event = threading.Event()
        self._pause_event.set()  # start "unpaused" (running) once .start() is called
        self._stop_event = threading.Event()

        self._card_cache: dict[tuple[str, str], str] = {}
        self._processed_this_run = 0

    # ------------------------------------------------------------------
    # Public controls (safe to call from the GUI thread)
    # ------------------------------------------------------------------

    def pause(self) -> None:
        self._pause_event.clear()
        self.status_changed.emit("PAUSED")

    def resume(self) -> None:
        self._pause_event.set()
        self.status_changed.emit("RUNNING")

    def stop(self) -> None:
        """Signal the worker to stop; does not block. Call wait() after this
        if the caller needs to know the thread has actually exited."""
        self._stop_event.set()
        self._pause_event.set()  # wake up a paused thread so it can observe stop
        self.status_changed.emit("STOPPED")

    def set_interval(self, interval_seconds: int) -> None:
        if interval_seconds not in ALLOWED_SIMULATION_INTERVALS:
            raise ValueError(
                f"interval_seconds must be one of {ALLOWED_SIMULATION_INTERVALS}, "
                f"got {interval_seconds}."
            )
        self.interval_seconds = interval_seconds

    # ------------------------------------------------------------------
    # Worker thread body
    # ------------------------------------------------------------------

    def _resolve_card_id(self, customer_id: str, card_last4: str) -> Optional[str]:
        key = (customer_id, str(card_last4))
        if key not in self._card_cache:
            cards = crud.list_cards_for_customer(customer_id, db_path=self.db_path)
            match = next((c for c in cards if c["last_four_digits"] == str(card_last4)), None)
            self._card_cache[key] = match["card_id"] if match else None
        return self._card_cache[key]

    def _sleep_interruptible(self) -> bool:
        """Sleep up to interval_seconds, checking stop/pause every 100ms.
        Returns False if stop was requested during the wait."""
        elapsed = 0.0
        while elapsed < self.interval_seconds:
            if self._stop_event.is_set():
                return False
            if not self._pause_event.is_set():
                # Paused: wait here without consuming interval time, so the
                # remaining wait resumes correctly once un-paused.
                self._pause_event.wait(timeout=_STOP_CHECK_INTERVAL)
                continue
            time.sleep(_STOP_CHECK_INTERVAL)
            elapsed += _STOP_CHECK_INTERVAL
        return not self._stop_event.is_set()

    def run(self) -> None:  # noqa: C901 - sequential simulation loop, kept together for clarity
        """Runs on the worker thread (QThread.start() calls this). Never
        call this method directly from the GUI thread."""
        try:
            df = pd.read_csv(
                self.csv_path,
                dtype={"transaction_id": str, "customer_id": str, "card_last4": str},
            )
        except Exception as exc:  # missing/corrupted CSV (Section 36)
            logger.error("Simulator failed to load %s: %s", self.csv_path, exc)
            self.row_failed.emit(0, 0, "", f"Could not load sample data: {exc}")
            self.finished_run.emit(0)
            return

        total_rows = len(df)
        # Cache thresholds once per run instead of re-reading app_settings
        # per row (risk_classifier docstring recommends this for bulk use).
        thresholds = get_risk_thresholds(db_path=self.db_path)
        self.status_changed.emit("RUNNING")

        for row_index, row in df.iterrows():
            if self._stop_event.is_set():
                break

            txn_id = str(row["transaction_id"])

            # Section 39/40: already processed in an earlier run -> skip,
            # don't re-predict and don't error.
            if crud.get_transaction(txn_id, db_path=self.db_path) is not None:
                self.row_skipped.emit(
                    int(row_index), total_rows, txn_id, "already processed in a previous run"
                )
                if not self._sleep_interruptible():
                    break
                continue

            card_id = self._resolve_card_id(row["customer_id"], row["card_last4"])
            if card_id is None:
                self.row_failed.emit(
                    int(row_index), total_rows, txn_id,
                    f"No card ending {row['card_last4']} found for customer {row['customer_id']}.",
                )
                if not self._sleep_interruptible():
                    break
                continue

            try:
                result = fd.process_transaction(
                    customer_id=row["customer_id"],
                    card_id=card_id,
                    amount=row["amount"],
                    transaction_time=datetime.now(),  # Section 22B: wall-clock, not CSV time
                    merchant=row.get("merchant", ""),
                    merchant_category=row.get("merchant_category", "Other"),
                    location=row.get("location", "Unknown"),
                    transaction_type=row.get("transaction_type", "Other"),
                    device=row.get("device", "Unknown"),
                    transaction_id=txn_id,
                    source_time=str(row.get("transaction_time", "")),
                    thresholds=thresholds,
                    db_path=self.db_path,
                )
            except (fd.TransactionValidationError, fd.DuplicateTransactionError) as exc:
                self.row_failed.emit(int(row_index), total_rows, txn_id, str(exc))
                if not self._sleep_interruptible():
                    break
                continue
            except fd.FraudDetectionError as exc:
                # Missing/mismatched model etc. — stop the run rather than
                # silently skipping every remaining row (Section 36/41).
                logger.error("Simulator stopped: %s", exc)
                self.row_failed.emit(int(row_index), total_rows, txn_id, str(exc))
                break

            self._processed_this_run += 1
            self.transaction_processed.emit(
                int(row_index),
                total_rows,
                SimulatedTransactionResult(
                    row_index=int(row_index),
                    total_rows=total_rows,
                    transaction_id=result.transaction_id,
                    customer_name=result.customer_name,
                    amount=result.amount,
                    transaction_time=result.transaction_time,
                    risk_level=result.risk_level,
                    decision=result.decision,
                    fraud_probability=result.fraud_probability,
                    alert_generated=result.alert_generated,
                ),
            )

            if not self._sleep_interruptible():
                break

        self.status_changed.emit("STOPPED")
        self.finished_run.emit(self._processed_this_run)
