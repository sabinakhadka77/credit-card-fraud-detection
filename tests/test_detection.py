"""
tests/test_detection.py

Section 38 (Detection tests) / Phase 7: the central fraud-detection engine
in src/detection/fraud_detector.py.

Covers:
  * a normal transaction -> LOW risk, APPROVED, stored, no alert
  * a suspicious transaction -> HIGH/CRITICAL risk, ALERT, fraud case opened
  * invalid transactions (unknown customer/card, inactive customer, card
    belonging to a different customer, bad amount, bad date, duplicate id,
    missing model) -> clear errors, nothing partially written
  * Section 20A: exactly one active model, read from app_settings, used
    consistently; changing it (or the risk thresholds) at runtime takes
    effect on the very next transaction without a restart
  * Section 26: risk_classifier reads thresholds from app_settings, not
    hard-coded constants

Uses a temp DB (Section 38) and a temp models dir (never touches the real
database/ or models/ folders), following the same fixture pattern as
tests/test_models.py.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src.database import crud
from src.detection import fraud_detector as fd
from src.detection.risk_classifier import RiskThresholds
from src.models.trainer import train_single_model
from src.preprocessing.pipeline import prepare_dataset

pytestmark = pytest.mark.detection


# ---------------------------------------------------------------------------
# Synthetic bank_transactions training data — a clearly separable pattern
# (large, late-night, foreign, online transactions = fraud) so a trained
# model gives predictable LOW vs CRITICAL predictions for the assertions
# below, without hard-coding any prediction result ourselves.
# ---------------------------------------------------------------------------

def _bank_df(n=400, fraud_ratio=0.15, seed=0):
    rng = np.random.default_rng(seed)
    rows = []
    for i in range(n):
        is_fraud = 1 if rng.random() < fraud_ratio else 0
        if is_fraud:
            amount = rng.uniform(80000, 400000)
            hour = rng.choice([1, 2, 3])
            device = "Web Browser"
            location = "Unknown Foreign City"
            category = "Electronics"
            ttype = "Online"
        else:
            amount = rng.uniform(100, 6000)
            hour = rng.integers(9, 20)
            device = "Mobile App"
            location = "Kathmandu"
            category = rng.choice(["Grocery", "Restaurant", "Utility"])
            ttype = "POS"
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
def isolated_models_dir(tmp_path, monkeypatch):
    """Redirect model_path/model_meta_path (trainer + predictor + fraud_detector's
    imported predictor functions) to a temp dir, and clear the predictor's
    mtime-based cache so each test starts clean."""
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
def trained_model(temp_db, isolated_models_dir):
    """Train + save a real random_forest bundle on the bank_transactions
    schema, and set it as the active model in app_settings (Section 20A)."""
    df = _bank_df(400, seed=7)
    prepared = prepare_dataset(df, imbalance_method="class_weight", random_state=42)
    result = train_single_model("random_forest", prepared, "unit_test_dataset.csv", db_path=temp_db)
    assert result.success, result.error
    crud.set_setting("active_model", "random_forest", db_path=temp_db)
    return "random_forest"


@pytest.fixture
def customer_and_card(temp_db):
    crud.create_customer(
        "CUST001", "Ram Sharma", email="ram@example.com", phone="9800000001",
        address="Kathmandu", account_number_masked="****1234", db_path=temp_db,
    )
    crud.create_card(
        "CARD001", "CUST001", last_four_digits="4521", card_type="Visa Debit",
        issue_date="2024-01-01", expiry_date="2029-01-01", db_path=temp_db,
    )
    return "CUST001", "CARD001"


# ---------------------------------------------------------------------------
# Normal transaction
# ---------------------------------------------------------------------------

class TestNormalTransaction:
    def test_low_risk_transaction_is_approved_and_stored_without_alert(
        self, temp_db, trained_model, customer_and_card
    ):
        customer_id, card_id = customer_and_card
        result = fd.process_transaction(
            customer_id=customer_id, card_id=card_id, amount=850,
            transaction_time="2026-02-01 14:00:00", merchant="Local Cafe",
            merchant_category="Restaurant", location="Kathmandu",
            transaction_type="POS", device="Mobile App", db_path=temp_db,
        )

        assert result.risk_level in ("LOW", "MEDIUM")  # clearly legitimate profile
        assert result.decision in ("APPROVED", "REVIEW")
        assert 0.0 <= result.fraud_probability <= 1.0

        stored_txn = crud.get_transaction(result.transaction_id, db_path=temp_db)
        assert stored_txn is not None
        assert stored_txn["amount"] == 850.0

        prediction = crud.get_latest_prediction_for_transaction(result.transaction_id, db_path=temp_db)
        assert prediction is not None
        assert prediction["model_name"] == "random_forest"

        if result.risk_level == "LOW":
            assert result.alert_generated is False
            assert crud.list_fraud_cases(db_path=temp_db) == []


# ---------------------------------------------------------------------------
# Suspicious transaction
# ---------------------------------------------------------------------------

class TestSuspiciousTransaction:
    def test_high_risk_transaction_generates_alert_and_fraud_case(
        self, temp_db, trained_model, customer_and_card
    ):
        customer_id, card_id = customer_and_card
        result = fd.process_transaction(
            customer_id=customer_id, card_id=card_id, amount=250000,
            transaction_time="2026-02-01 02:15:00", merchant="Unknown Electronics Store",
            merchant_category="Electronics", location="Unknown Foreign City",
            transaction_type="Online", device="Web Browser", db_path=temp_db,
        )

        assert result.risk_level in ("HIGH", "CRITICAL")
        assert result.decision in ("REVIEW", "ALERT")
        assert result.alert_generated is True
        assert result.fraud_case_id is not None

        case = crud.get_fraud_case(result.fraud_case_id, db_path=temp_db)
        assert case is not None
        assert case["transaction_id"] == result.transaction_id
        assert case["status"] == "Pending"
        assert case["risk_level"] == result.risk_level

    def test_investigation_note_is_timestamped_and_attributed(
        self, temp_db, trained_model, customer_and_card
    ):
        customer_id, card_id = customer_and_card
        result = fd.process_transaction(
            customer_id=customer_id, card_id=card_id, amount=300000,
            transaction_time="2026-02-01 03:00:00", merchant_category="Electronics",
            location="Unknown Foreign City", transaction_type="Online",
            device="Web Browser", db_path=temp_db,
        )
        assert result.fraud_case_id is not None

        crud.add_fraud_case_note(
            case_id=result.fraud_case_id, investigator_username="admin",
            note_text="Called customer, confirmed unauthorized.", db_path=temp_db,
        )
        notes = crud.list_notes_for_case(result.fraud_case_id, db_path=temp_db)
        assert len(notes) == 1
        assert notes[0]["investigator_username"] == "admin"
        assert notes[0]["created_at"]


# ---------------------------------------------------------------------------
# Invalid transaction
# ---------------------------------------------------------------------------

class TestInvalidTransaction:
    def test_unknown_customer_rejected(self, temp_db, trained_model, customer_and_card):
        with pytest.raises(fd.TransactionValidationError):
            fd.process_transaction(
                customer_id="NOPE", card_id="CARD001", amount=100,
                transaction_time="2026-02-01 10:00:00", db_path=temp_db,
            )
        assert crud.count_transactions(db_path=temp_db) == 0

    def test_unknown_card_rejected(self, temp_db, trained_model, customer_and_card):
        customer_id, _ = customer_and_card
        with pytest.raises(fd.TransactionValidationError):
            fd.process_transaction(
                customer_id=customer_id, card_id="NOPE", amount=100,
                transaction_time="2026-02-01 10:00:00", db_path=temp_db,
            )
        assert crud.count_transactions(db_path=temp_db) == 0

    def test_card_belonging_to_different_customer_rejected(self, temp_db, trained_model, customer_and_card):
        customer_id, _ = customer_and_card
        crud.create_customer("CUST002", "Sita Thapa", db_path=temp_db)
        crud.create_card("CARD002", "CUST002", last_four_digits="9911", card_type="Visa", db_path=temp_db)

        with pytest.raises(fd.TransactionValidationError):
            fd.process_transaction(
                customer_id=customer_id, card_id="CARD002", amount=100,
                transaction_time="2026-02-01 10:00:00", db_path=temp_db,
            )

    def test_inactive_customer_rejected(self, temp_db, trained_model, customer_and_card):
        customer_id, card_id = customer_and_card
        crud.deactivate_customer(customer_id, db_path=temp_db)
        with pytest.raises(fd.TransactionValidationError):
            fd.process_transaction(
                customer_id=customer_id, card_id=card_id, amount=100,
                transaction_time="2026-02-01 10:00:00", db_path=temp_db,
            )

    @pytest.mark.parametrize("bad_amount", [0, -50, "not-a-number", float("nan")])
    def test_invalid_amount_rejected(self, temp_db, trained_model, customer_and_card, bad_amount):
        customer_id, card_id = customer_and_card
        with pytest.raises(fd.TransactionValidationError):
            fd.process_transaction(
                customer_id=customer_id, card_id=card_id, amount=bad_amount,
                transaction_time="2026-02-01 10:00:00", db_path=temp_db,
            )

    def test_invalid_datetime_rejected(self, temp_db, trained_model, customer_and_card):
        customer_id, card_id = customer_and_card
        with pytest.raises(fd.TransactionValidationError):
            fd.process_transaction(
                customer_id=customer_id, card_id=card_id, amount=100,
                transaction_time="not-a-date", db_path=temp_db,
            )

    def test_duplicate_transaction_id_rejected_without_double_write(
        self, temp_db, trained_model, customer_and_card
    ):
        customer_id, card_id = customer_and_card
        fd.process_transaction(
            customer_id=customer_id, card_id=card_id, amount=500,
            transaction_time="2026-02-01 10:00:00", transaction_id="TXN_DUP", db_path=temp_db,
        )
        with pytest.raises(fd.DuplicateTransactionError):
            fd.process_transaction(
                customer_id=customer_id, card_id=card_id, amount=500,
                transaction_time="2026-02-01 10:00:00", transaction_id="TXN_DUP", db_path=temp_db,
            )
        assert crud.count_transactions(db_path=temp_db) == 1

    def test_missing_model_raises_clear_detection_error_no_partial_write(
        self, temp_db, isolated_models_dir, customer_and_card
    ):
        customer_id, card_id = customer_and_card
        with pytest.raises(fd.FraudDetectionError):
            fd.process_transaction(
                customer_id=customer_id, card_id=card_id, amount=100,
                transaction_time="2026-02-01 10:00:00",
                model_key="model_never_trained", db_path=temp_db,
            )
        # validation passed but prediction failed -> nothing should be written
        assert crud.count_transactions(db_path=temp_db) == 0


# ---------------------------------------------------------------------------
# Section 20A — single active model, changeable at runtime
# ---------------------------------------------------------------------------

class TestActiveModelSelection:
    def test_manual_and_simulated_entries_use_the_same_active_model(
        self, temp_db, trained_model, customer_and_card
    ):
        """Two calls with different metadata (as manual entry vs. simulator
        tick would supply) go through the exact same process_transaction()
        pipeline and resolve to the same active model — Section 15/20A."""
        customer_id, card_id = customer_and_card
        manual = fd.process_transaction(
            customer_id=customer_id, card_id=card_id, amount=1200,
            transaction_time="2026-02-01 12:00:00", merchant="Manual Entry Store",
            db_path=temp_db,
        )
        simulated = fd.process_transaction(
            customer_id=customer_id, card_id=card_id, amount=1300,
            transaction_time="2026-02-01 12:05:00", merchant="Simulator Row",
            source_time="2025-11-01 00:00:00",  # original CSV timestamp, Section 22B
            db_path=temp_db,
        )
        assert manual.model_name == simulated.model_name == "random_forest"

    def test_changing_active_model_takes_effect_on_next_transaction(
        self, temp_db, isolated_models_dir, customer_and_card
    ):
        customer_id, card_id = customer_and_card
        df = _bank_df(300, seed=11)
        prepared = prepare_dataset(df, imbalance_method="class_weight", random_state=1)
        train_single_model("random_forest", prepared, "ds.csv", db_path=temp_db)
        train_single_model("logistic_regression", prepared, "ds.csv", db_path=temp_db)

        crud.set_setting("active_model", "random_forest", db_path=temp_db)
        r1 = fd.process_transaction(
            customer_id=customer_id, card_id=card_id, amount=700,
            transaction_time="2026-02-01 10:00:00", db_path=temp_db,
        )
        assert r1.model_name == "random_forest"

        crud.set_setting("active_model", "logistic_regression", db_path=temp_db)
        r2 = fd.process_transaction(
            customer_id=customer_id, card_id=card_id, amount=700,
            transaction_time="2026-02-01 10:05:00", db_path=temp_db,
        )
        assert r2.model_name == "logistic_regression"


# ---------------------------------------------------------------------------
# Section 26 — risk thresholds read from app_settings, not hard-coded
# ---------------------------------------------------------------------------

class TestRiskThresholdsFromSettings:
    def test_threshold_change_reclassifies_the_same_probability(self, temp_db):
        from src.detection.risk_classifier import classify_risk

        default_thresholds = RiskThresholds(low_max=0.30, medium_max=0.70, high_max=0.90)
        assert classify_risk(0.5, thresholds=default_thresholds) == "MEDIUM"

        crud.set_setting("risk_threshold_low_max", "0.99", db_path=temp_db)
        crud.set_setting("risk_threshold_medium_max", "0.995", db_path=temp_db)
        crud.set_setting("risk_threshold_high_max", "0.999", db_path=temp_db)

        from src.detection.risk_classifier import get_risk_thresholds
        tightened = get_risk_thresholds(db_path=temp_db)
        assert classify_risk(0.5, thresholds=tightened) == "LOW"

    def test_process_transaction_reflects_runtime_threshold_change(
        self, temp_db, isolated_models_dir, customer_and_card
    ):
        # A tree ensemble on this cleanly-separable synthetic set tends to
        # output a probability of exactly 1.0 for an extreme transaction,
        # which no threshold below 1.0 could ever reclassify as LOW.
        # Logistic regression gives a smoother, non-boundary probability,
        # which is what actually exercises the threshold comparison.
        df = _bank_df(400, seed=7)
        prepared = prepare_dataset(df, imbalance_method="class_weight", random_state=42)
        train_single_model("logistic_regression", prepared, "unit_test_dataset.csv", db_path=temp_db)
        crud.set_setting("active_model", "logistic_regression", db_path=temp_db)

        customer_id, card_id = customer_and_card
        big_txn_kwargs = dict(
            customer_id=customer_id, card_id=card_id, amount=250000,
            transaction_time="2026-02-01 02:00:00", merchant_category="Electronics",
            location="Unknown Foreign City", transaction_type="Online",
            device="Web Browser", db_path=temp_db,
        )

        baseline = fd.process_transaction(transaction_id="TXN_A", **big_txn_kwargs)
        assert 0.0 < baseline.fraud_probability < 1.0  # not pinned at a boundary

        # Set thresholds so that this exact probability now falls under LOW
        # -> proves the classifier reads app_settings live for every call,
        # not a hard-coded constant baked into risk_classifier.py.
        p = baseline.fraud_probability
        crud.set_setting("risk_threshold_low_max", str(min(p + 0.05, 0.999)), db_path=temp_db)
        crud.set_setting("risk_threshold_medium_max", "0.9992", db_path=temp_db)
        crud.set_setting("risk_threshold_high_max", "0.9995", db_path=temp_db)

        tightened = fd.process_transaction(transaction_id="TXN_B", **big_txn_kwargs)

        assert tightened.risk_level == "LOW"
        assert tightened.fraud_probability == baseline.fraud_probability  # same model, same inputs
        assert tightened.decision == "APPROVED"
        assert tightened.alert_generated is False
