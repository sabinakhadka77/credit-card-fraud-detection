"""
tests/test_dataset_sync.py

Regression tests for a real bug: a fresh database (schema initialized,
demo data never generated) leaves every row of demo_transactions.csv
referencing a customer/card that doesn't exist, so the Offline Simulator
fails every single row with "No card ending X found for customer Y" and
Live Monitor shows Processed 0 / Remaining <all> forever.

Covers:
  * check_dataset_sync() correctly detects a fully out-of-sync (unseeded)
    database vs. a fully synced one vs. a partially synced one
  * demo_simulation_stats()'s new ground-truth-vs-prediction breakdown
    (predicted_fraud / true_positives / false_positives / false_negatives)
"""

from __future__ import annotations

import pandas as pd
import pytest

from src.database import crud
from src.detection import transaction_monitor as tm
from src.detection.simulator_worker import SimulatorWorker
from src.models.trainer import train_single_model
from src.preprocessing.pipeline import prepare_dataset

pytestmark = pytest.mark.simulation


def _bank_training_df(n=300, seed=3):
    import numpy as np

    rng = np.random.default_rng(seed)
    rows = []
    for i in range(n):
        is_fraud = 1 if rng.random() < 0.15 else 0
        if is_fraud:
            amount = rng.uniform(80000, 400000)
            hour = rng.choice([1, 2, 3])
        else:
            amount = rng.uniform(100, 6000)
            hour = rng.integers(9, 20)
        rows.append({
            "amount": amount,
            "transaction_time": f"2026-01-{(i % 28) + 1:02d} {hour:02d}:00:00",
            "merchant_category": "Electronics" if is_fraud else "Grocery",
            "location": "Unknown Foreign City" if is_fraud else "Kathmandu",
            "device": "Web Browser" if is_fraud else "Mobile App",
            "transaction_type": "Online" if is_fraud else "POS",
            "is_fraud": is_fraud,
        })
    return pd.DataFrame(rows)


@pytest.fixture
def isolated_models_dir(tmp_path, monkeypatch):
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


@pytest.fixture
def trained_active_model(temp_db, isolated_models_dir):
    df = _bank_training_df()
    prepared = prepare_dataset(df, imbalance_method="class_weight", random_state=42)
    result = train_single_model("random_forest", prepared, "unit_test_dataset.csv", db_path=temp_db)
    assert result.success
    crud.set_setting("active_model", "random_forest", db_path=temp_db)
    return "random_forest"


@pytest.fixture
def demo_csv(tmp_path):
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
    ]
    path = tmp_path / "demo_transactions.csv"
    pd.DataFrame(rows).to_csv(path, index=False)
    return path


def _run_worker_sync(worker: SimulatorWorker, qtbot, timeout_ms: int = 15000) -> list:
    collected, failed = [], []
    worker.transaction_processed.connect(lambda i, t, payload: collected.append(payload))
    worker.row_failed.connect(lambda i, t, txn_id, msg: failed.append((txn_id, msg)))
    with qtbot.waitSignal(worker.finished_run, timeout=timeout_ms):
        worker.start()
    worker.wait()
    return collected, failed


class TestDatasetSyncDetection:
    def test_unseeded_database_is_completely_out_of_sync(self, temp_db, demo_csv):
        """The exact real-world bug: schema initialized, but 'Generate Demo
        Data' / 'Reset Demo Data' was never run, so customers/cards don't
        exist yet at all."""
        status = tm.check_dataset_sync(csv_path=demo_csv, db_path=temp_db)
        assert status.total_rows == 3
        assert status.valid_rows == 0
        assert status.is_completely_out_of_sync is True
        assert status.is_synced is False

    def test_fully_seeded_database_is_synced(self, temp_db, demo_csv):
        crud.create_customer("CUST001", "Ram Sharma", db_path=temp_db)
        crud.create_card("CARD001", "CUST001", "4521", "Visa Debit", db_path=temp_db)
        crud.create_customer("CUST002", "Sita Thapa", db_path=temp_db)
        crud.create_card("CARD002", "CUST002", "7788", "Mastercard Credit", db_path=temp_db)

        status = tm.check_dataset_sync(csv_path=demo_csv, db_path=temp_db)
        assert status.is_synced is True
        assert status.is_completely_out_of_sync is False
        assert status.invalid_rows == 0

    def test_partially_seeded_database_is_partially_out_of_sync(self, temp_db, demo_csv):
        # Only CUST001 exists; CUST002's row will fail, but it's not
        # "completely" out of sync since CUST001's rows are fine.
        crud.create_customer("CUST001", "Ram Sharma", db_path=temp_db)
        crud.create_card("CARD001", "CUST001", "4521", "Visa Debit", db_path=temp_db)

        status = tm.check_dataset_sync(csv_path=demo_csv, db_path=temp_db)
        assert status.is_synced is False
        assert status.is_completely_out_of_sync is False
        assert status.valid_rows == 2  # the two CUST001 rows
        assert status.invalid_rows == 1  # the CUST002 row

    def test_simulator_fails_every_row_on_unseeded_database(self, temp_db, trained_active_model, demo_csv):
        """Confirms the actual symptom reported: every row fails with 'No
        card found', and nothing gets processed."""
        worker = SimulatorWorker(interval_seconds=1, csv_path=demo_csv, db_path=temp_db)

        # Run synchronously (no GUI event loop needed for this assertion —
        # SimulatorWorker.run() is a plain method, QThread.start() is only
        # needed when we actually want the background-thread behavior).
        collected, failed = [], []
        worker.transaction_processed.connect(lambda i, t, payload: collected.append(payload))
        worker.row_failed.connect(lambda i, t, txn_id, msg: failed.append((txn_id, msg)))
        worker.run()  # run synchronously on the test thread (no GUI needed for this assertion)

        assert len(collected) == 0
        assert len(failed) == 3
        assert all("No card ending" in msg for _, msg in failed)

        stats = tm.demo_simulation_stats(csv_path=demo_csv, db_path=temp_db)
        assert stats.processed == 0
        assert stats.remaining == stats.sample_loaded


class TestGroundTruthVsPrediction:
    def test_stats_include_confusion_breakdown(
        self, qtbot, temp_db, trained_active_model, demo_csv
    ):
        crud.create_customer("CUST001", "Ram Sharma", db_path=temp_db)
        crud.create_card("CARD001", "CUST001", "4521", "Visa Debit", db_path=temp_db)
        crud.create_customer("CUST002", "Sita Thapa", db_path=temp_db)
        crud.create_card("CARD002", "CUST002", "7788", "Mastercard Credit", db_path=temp_db)

        worker = SimulatorWorker(interval_seconds=1, csv_path=demo_csv, db_path=temp_db)
        _run_worker_sync(worker, qtbot)

        stats = tm.demo_simulation_stats(csv_path=demo_csv, db_path=temp_db)
        assert stats.processed == 3
        # ground truth vs prediction bookkeeping must be internally consistent
        assert stats.true_positives + stats.false_positives == stats.predicted_fraud
        assert stats.true_positives <= stats.fraud
        assert stats.false_negatives <= stats.fraud
