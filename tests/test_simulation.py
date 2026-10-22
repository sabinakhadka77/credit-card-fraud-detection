"""
tests/test_simulation.py

Section 38 (Simulation tests) / Phase 8: the Offline Transaction Simulator
(src/detection/simulator_worker.py) and its read-side support
(src/detection/transaction_monitor.py).

Covers:
  * loading sample data (a small synthetic demo CSV, not the real 1,000-row
    file, so tests stay fast)
  * sequential transaction processing through the SAME central engine used
    by manual entry (Section 15/41)
  * alert generation for a clearly-fraudulent row
  * the worker actually runs on a background QThread and start/pause/stop
    work without blocking the calling (test/GUI) thread
  * demo_simulation_stats() numbers are computed dynamically, never
    hard-coded (Section 39)

Uses a temp DB and a temp models dir (never touches database/ or models/),
following the same fixture pattern as tests/test_models.py and
tests/test_detection.py. Requires pytest-qt (`qt_api = pyside6` in
pytest.ini) for the qtbot fixture.
"""

from __future__ import annotations

import json

import numpy as np
import pandas as pd
import pytest

from src.database import crud
from src.detection import transaction_monitor as tm
from src.detection.simulator_worker import SimulatorWorker
from src.models.trainer import train_single_model
from src.preprocessing.pipeline import prepare_dataset

pytestmark = pytest.mark.simulation


# ---------------------------------------------------------------------------
# Shared fixtures
# ---------------------------------------------------------------------------

@pytest.fixture
def isolated_models_dir(tmp_path, monkeypatch):
    """Same pattern as tests/test_models.py::isolated_models_dir — redirect
    model paths to a temp dir so tests never write into the real models/."""
    import config.settings as settings
    import src.models.trainer as trainer_module
    import src.models.predictor as predictor_module

    def fake_model_path(key):
        return tmp_path / f"{key}.pkl"

    def fake_meta_path(key):
        return tmp_path / f"{key}_meta.json"

    def fake_versioned_path(key, version):
        return tmp_path / f"{key}_v{version}.pkl"

    def fake_versioned_meta_path(key, version):
        return tmp_path / f"{key}_v{version}_meta.json"

    monkeypatch.setattr(settings, "model_path", fake_model_path)
    monkeypatch.setattr(settings, "model_meta_path", fake_meta_path)
    monkeypatch.setattr(settings, "model_versioned_path", fake_versioned_path)
    monkeypatch.setattr(settings, "model_versioned_meta_path", fake_versioned_meta_path)
    monkeypatch.setattr(trainer_module, "model_path", fake_model_path)
    monkeypatch.setattr(trainer_module, "model_meta_path", fake_meta_path)
    monkeypatch.setattr(trainer_module, "model_versioned_path", fake_versioned_path)
    monkeypatch.setattr(trainer_module, "model_versioned_meta_path", fake_versioned_meta_path)
    monkeypatch.setattr(predictor_module, "model_path", fake_model_path)
    predictor_module.clear_model_cache()
    return tmp_path


def _bank_training_df(n=300, fraud_ratio=0.15, seed=0):
    """Clearly-separable synthetic training data: large, late-night, online,
    web-browser transactions = fraud (mirrors tests/test_detection.py)."""
    rng = np.random.default_rng(seed)
    rows = []
    for i in range(n):
        is_fraud = 1 if rng.random() < fraud_ratio else 0
        if is_fraud:
            amount = rng.uniform(80000, 400000)
            hour = rng.choice([1, 2, 3])
            device, location, category, ttype = "Web Browser", "Unknown Foreign City", "Electronics", "Online"
        else:
            amount = rng.uniform(100, 6000)
            hour = rng.integers(9, 20)
            device, location, category, ttype = "Mobile App", "Kathmandu", "Grocery", "POS"
        rows.append({
            "amount": amount,
            "transaction_time": f"2026-01-{(i % 28) + 1:02d} {hour:02d}:00:00",
            "merchant_category": category,
            "location": location,
            "device": device,
            "transaction_type": ttype,
            "is_fraud": is_fraud,
        })
    return pd.DataFrame(rows)


@pytest.fixture
def trained_active_model(temp_db, isolated_models_dir):
    """Train and activate a random_forest model against the temp DB/models
    dir, matching what Settings/Section 20A would do in the running app."""
    df = _bank_training_df()
    prepared = prepare_dataset(df, imbalance_method="class_weight", random_state=42)
    result = train_single_model("random_forest", prepared, "unit_test_dataset.csv", db_path=temp_db)
    assert result.success
    crud.set_setting("active_model", "random_forest", db_path=temp_db)
    return "random_forest"


@pytest.fixture
def seeded_customers_and_cards(temp_db):
    """Two customers, one card each — enough to resolve card_last4 lookups
    in the sample CSV below."""
    crud.create_customer("CUST001", "Ram Sharma", db_path=temp_db)
    crud.create_card("CARD001", "CUST001", "4521", "Visa Debit", db_path=temp_db)
    crud.create_customer("CUST002", "Sita Thapa", db_path=temp_db)
    crud.create_card("CARD002", "CUST002", "7788", "Mastercard Credit", db_path=temp_db)
    return None


@pytest.fixture
def demo_csv(tmp_path):
    """A small, fast, synthetic demo_transactions.csv (Section 14 schema) —
    3 clearly-legitimate rows + 1 clearly-fraudulent row (matches the
    separable pattern trained_active_model was fit on)."""
    rows = [
        dict(transaction_id="TXN00001", customer_id="CUST001", customer_name="Ram Sharma",
             card_last4="4521", amount=1200, transaction_time="2026-06-01 10:00:00",
             merchant="City Mart", merchant_category="Grocery", location="Kathmandu",
             transaction_type="POS", device="Mobile App", is_fraud=0),
        dict(transaction_id="TXN00002", customer_id="CUST002", customer_name="Sita Thapa",
             card_last4="7788", amount=2500, transaction_time="2026-06-01 11:00:00",
             merchant="Bhat-Bhateni", merchant_category="Grocery", location="Kathmandu",
             transaction_type="POS", device="Mobile App", is_fraud=0),
        dict(transaction_id="TXN00003", customer_id="CUST001", customer_name="Ram Sharma",
             card_last4="4521", amount=185000, transaction_time="2026-06-01 02:00:00",
             merchant="Unknown Electronics", merchant_category="Electronics",
             location="Unknown Foreign City", transaction_type="Online",
             device="Web Browser", is_fraud=1),
        dict(transaction_id="TXN00004", customer_id="CUST002", customer_name="Sita Thapa",
             card_last4="7788", amount=900, transaction_time="2026-06-01 12:00:00",
             merchant="Sajha Fuel", merchant_category="Fuel", location="Kathmandu",
             transaction_type="POS", device="Mobile App", is_fraud=0),
    ]
    path = tmp_path / "demo_transactions.csv"
    pd.DataFrame(rows).to_csv(path, index=False)
    return path


def _run_worker_sync(worker: SimulatorWorker, qtbot, timeout_ms: int = 15000) -> list:
    """Start the worker and block the TEST thread (not the worker) until it
    finishes, collecting every transaction_processed payload in order."""
    collected = []
    worker.transaction_processed.connect(lambda i, t, payload: collected.append(payload))
    with qtbot.waitSignal(worker.finished_run, timeout=timeout_ms):
        worker.start()
    worker.wait()
    return collected


# ---------------------------------------------------------------------------
# 1. Loading sample data
# ---------------------------------------------------------------------------

class TestSampleDataLoading:
    def test_worker_loads_csv_and_reports_total_rows(
        self, qtbot, temp_db, trained_active_model, seeded_customers_and_cards, demo_csv
    ):
        worker = SimulatorWorker(interval_seconds=1, csv_path=demo_csv, db_path=temp_db)
        results = _run_worker_sync(worker, qtbot)
        assert len(results) == 4
        assert all(r.total_rows == 4 for r in results)

    def test_missing_csv_reports_failure_without_crashing(self, qtbot, temp_db, tmp_path):
        worker = SimulatorWorker(
            interval_seconds=1, csv_path=tmp_path / "does_not_exist.csv", db_path=temp_db
        )
        failures = []
        worker.row_failed.connect(lambda i, t, txn, msg: failures.append(msg))
        with qtbot.waitSignal(worker.finished_run, timeout=5000):
            worker.start()
        worker.wait()
        assert len(failures) == 1
        assert "Could not load sample data" in failures[0]


# ---------------------------------------------------------------------------
# 2. Sequential processing through the central engine
# ---------------------------------------------------------------------------

class TestSequentialProcessing:
    def test_rows_processed_in_file_order_and_stored(
        self, qtbot, temp_db, trained_active_model, seeded_customers_and_cards, demo_csv
    ):
        worker = SimulatorWorker(interval_seconds=1, csv_path=demo_csv, db_path=temp_db)
        results = _run_worker_sync(worker, qtbot)

        assert [r.transaction_id for r in results] == ["TXN00001", "TXN00002", "TXN00003", "TXN00004"]

        # Every row actually landed in the transactions + fraud_predictions
        # tables via the same fraud_detector.process_transaction() the
        # manual form uses — not a simulator-only shortcut.
        for txn_id in ("TXN00001", "TXN00002", "TXN00003", "TXN00004"):
            assert crud.get_transaction(txn_id, db_path=temp_db) is not None
            pred = crud.get_latest_prediction_for_transaction(txn_id, db_path=temp_db)
            assert pred is not None
            assert pred["model_name"] == "random_forest"

    def test_wall_clock_time_used_not_original_csv_time(
        self, qtbot, temp_db, trained_active_model, seeded_customers_and_cards, demo_csv
    ):
        worker = SimulatorWorker(interval_seconds=1, csv_path=demo_csv, db_path=temp_db)
        _run_worker_sync(worker, qtbot)

        txn = crud.get_transaction("TXN00001", db_path=temp_db)
        # Section 22B: stored transaction_time is real-time (today), the
        # original CSV timestamp (2026-06-01) is preserved as source_time.
        assert not txn["transaction_time"].startswith("2026-06-01")
        assert txn["source_time"] == "2026-06-01 10:00:00"

    def test_already_processed_row_is_skipped_not_reprocessed(
        self, qtbot, temp_db, trained_active_model, seeded_customers_and_cards, demo_csv
    ):
        worker1 = SimulatorWorker(interval_seconds=1, csv_path=demo_csv, db_path=temp_db)
        first_run = _run_worker_sync(worker1, qtbot)
        assert len(first_run) == 4

        worker2 = SimulatorWorker(interval_seconds=1, csv_path=demo_csv, db_path=temp_db)
        skipped = []
        worker2.row_skipped.connect(lambda i, t, txn, reason: skipped.append(txn))
        second_run = _run_worker_sync(worker2, qtbot)

        assert len(second_run) == 0  # nothing new predicted
        assert set(skipped) == {"TXN00001", "TXN00002", "TXN00003", "TXN00004"}


# ---------------------------------------------------------------------------
# 3. Alert generation
# ---------------------------------------------------------------------------

class TestAlertGeneration:
    def test_high_value_odd_hour_row_raises_alert_and_case(
        self, qtbot, temp_db, trained_active_model, seeded_customers_and_cards, demo_csv
    ):
        worker = SimulatorWorker(interval_seconds=1, csv_path=demo_csv, db_path=temp_db)
        results = _run_worker_sync(worker, qtbot)

        fraud_row = next(r for r in results if r.transaction_id == "TXN00003")
        assert fraud_row.risk_level in ("HIGH", "CRITICAL")
        assert fraud_row.alert_generated is True

        cases = crud.list_fraud_cases(db_path=temp_db)
        assert any(c["transaction_id"] == "TXN00003" for c in cases)

    def test_normal_row_does_not_raise_alert(
        self, qtbot, temp_db, trained_active_model, seeded_customers_and_cards, demo_csv
    ):
        worker = SimulatorWorker(interval_seconds=1, csv_path=demo_csv, db_path=temp_db)
        results = _run_worker_sync(worker, qtbot)

        normal_row = next(r for r in results if r.transaction_id == "TXN00001")
        assert normal_row.risk_level == "LOW"
        assert normal_row.alert_generated is False


# ---------------------------------------------------------------------------
# 4. Thread start / pause / stop responsiveness (Section 22A)
# ---------------------------------------------------------------------------

class TestThreadControl:
    def test_worker_runs_on_a_separate_thread(
        self, qtbot, temp_db, trained_active_model, seeded_customers_and_cards, demo_csv
    ):
        import threading

        from PySide6.QtCore import Qt

        worker = SimulatorWorker(interval_seconds=1, csv_path=demo_csv, db_path=temp_db)
        seen_thread_ids = []
        # Qt.DirectConnection: without it, PySide6 queues callbacks connected
        # to a plain Python callable (no owning QObject) onto the thread that
        # *created* the sender -- here, the main/caller thread -- regardless
        # of which thread actually emits. That queuing is what let this
        # assertion pass even when work runs on the GUI thread, so it proved
        # nothing. DirectConnection forces the lambda to run synchronously in
        # whichever thread calls .emit(), which is the real thing we want to
        # verify here.
        worker.transaction_processed.connect(
            lambda i, t, payload: seen_thread_ids.append(threading.get_ident()),
            Qt.DirectConnection,
        )
        caller_thread_id = threading.get_ident()

        with qtbot.waitSignal(worker.finished_run, timeout=15000):
            worker.start()  # returns immediately; run() executes on the worker thread
        worker.wait()

        assert len(seen_thread_ids) == 4
        # All prediction work happened off the calling thread -- proof the
        # detection pipeline (and its SQLite writes) really ran in run() on
        # the QThread, not synchronously inside start() on the caller.
        assert all(tid != caller_thread_id for tid in seen_thread_ids)
        assert worker.isRunning() is False  # finished cleanly

    def test_stop_interrupts_before_all_rows_processed(
        self, qtbot, temp_db, trained_active_model, seeded_customers_and_cards, demo_csv
    ):
        # Long interval so we have time to call stop() well before the
        # first sleep would naturally elapse, proving stop() doesn't wait
        # out the full interval (Section 22A responsiveness).
        worker = SimulatorWorker(interval_seconds=10, csv_path=demo_csv, db_path=temp_db)
        processed = []
        worker.transaction_processed.connect(lambda i, t, payload: processed.append(payload))

        worker.start()
        qtbot.wait(300)  # let it process row 1 and enter its 10s sleep
        worker.stop()
        # qtbot.waitSignal() only actually blocks when used as a context
        # manager (or via an explicit .wait() call) -- the SignalBlocker it
        # returns does nothing on its own. Checking .signal_triggered right
        # after construction, as this test did before, always reads False.
        with qtbot.waitSignal(worker.finished_run, timeout=3000) as finished:
            pass
        assert finished.signal_triggered  # exits promptly, not after 10s
        assert 1 <= len(processed) < 4

    def test_pause_then_resume_continues_processing(
        self, qtbot, temp_db, trained_active_model, seeded_customers_and_cards, demo_csv
    ):
        worker = SimulatorWorker(interval_seconds=1, csv_path=demo_csv, db_path=temp_db)
        processed = []
        worker.transaction_processed.connect(lambda i, t, payload: processed.append(payload))

        worker.start()
        qtbot.wait(200)
        worker.pause()
        count_while_paused = len(processed)
        qtbot.wait(1500)  # if pause didn't work, more rows would appear here
        assert len(processed) == count_while_paused

        worker.resume()
        with qtbot.waitSignal(worker.finished_run, timeout=15000):
            pass
        worker.wait()
        assert len(processed) == 4


# ---------------------------------------------------------------------------
# Section 39: dynamically-computed verification stats
# ---------------------------------------------------------------------------

class TestDemoSimulationStats:
    def test_stats_computed_dynamically_not_hardcoded(
        self, qtbot, temp_db, trained_active_model, seeded_customers_and_cards, demo_csv
    ):
        before = tm.demo_simulation_stats(csv_path=demo_csv, db_path=temp_db)
        assert before.sample_loaded == 4
        assert before.legitimate == 3
        assert before.fraud == 1
        assert before.processed == 0
        assert before.remaining == 4
        assert before.detected_high_risk == 0

        worker = SimulatorWorker(interval_seconds=1, csv_path=demo_csv, db_path=temp_db)
        _run_worker_sync(worker, qtbot)

        after = tm.demo_simulation_stats(csv_path=demo_csv, db_path=temp_db)
        assert after.processed == 4
        assert after.remaining == 0
        assert after.detected_high_risk >= 1  # at least the CRITICAL/HIGH fraud row

    def test_recent_transactions_feed_shows_customer_names(
        self, qtbot, temp_db, trained_active_model, seeded_customers_and_cards, demo_csv
    ):
        worker = SimulatorWorker(interval_seconds=1, csv_path=demo_csv, db_path=temp_db)
        _run_worker_sync(worker, qtbot)

        feed = tm.recent_transactions_feed(limit=10, db_path=temp_db)
        assert len(feed) == 4
        names = {row.customer_name for row in feed}
        assert names == {"Ram Sharma", "Sita Thapa"}  # names, not bare customer_id (Section 7)
