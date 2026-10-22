"""
tests/test_card_auto_block.py

Doc item 4: a CRITICAL-risk transaction automatically blocks the card;
an investigator later marking the resulting case a false positive
automatically unblocks it again. Also covers the severity-labeled,
ML-vs-rule-engine explanation format (doc items 1, 14).

Uses a transaction matching the synthetic "fraud cluster" the test model
is trained on (near-perfect separation -> fraud_probability close to 1.0
-> reliably CRITICAL under default thresholds) so the auto-block behavior
under test doesn't depend on threshold trickery.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src.database import crud
from src.detection import fraud_detector as fd
from src.detection import investigation as inv
from src.detection.risk_classifier import RiskThresholds
from src.models.trainer import train_single_model
from src.preprocessing.pipeline import prepare_dataset

pytestmark = pytest.mark.detection

# The synthetic training data below gives the model near-perfect separation
# between the two clusters, so a transaction matching the "fraud" cluster
# scores a fraud_probability close to 1.0 -- reliably CRITICAL under the
# default thresholds (high_max=0.90) without needing to force anything.
FRAUD_PATTERN = dict(
    amount=300000, transaction_time="2026-02-01 02:00:00", merchant_category="Electronics",
    location="Unknown Foreign City", transaction_type="Online", device="Web Browser",
)


def _bank_df(n=200, seed=1):
    rng = np.random.default_rng(seed)
    rows = []
    for i in range(n):
        is_fraud = 1 if rng.random() < 0.15 else 0
        rows.append({
            "amount": rng.uniform(80000, 400000) if is_fraud else rng.uniform(100, 6000),
            "transaction_time": f"2026-01-{(i % 28) + 1:02d} {(1 if is_fraud else 12):02d}:00:00",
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
def trained_model(temp_db, isolated_models_dir):
    df = _bank_df()
    prepared = prepare_dataset(df, imbalance_method="class_weight", random_state=42)
    result = train_single_model("random_forest", prepared, "unit_test_dataset.csv", db_path=temp_db)
    assert result.success, result.error
    crud.set_setting("active_model", "random_forest", db_path=temp_db)
    return "random_forest"


@pytest.fixture
def customer_and_card(temp_db):
    crud.create_customer("CUST001", "Ram Sharma", db_path=temp_db)
    crud.create_card("CARD001", "CUST001", "4521", "Visa Debit", db_path=temp_db)
    return "CUST001", "CARD001"


@pytest.fixture
def admin(temp_db):
    crud.create_user("officer1", "hashed:pw", role="admin", db_path=temp_db)
    return "officer1"


class TestAutoBlock:
    def test_critical_transaction_blocks_card(self, temp_db, trained_model, customer_and_card):
        customer_id, card_id = customer_and_card
        result = fd.process_transaction(
            customer_id=customer_id, card_id=card_id, **FRAUD_PATTERN, db_path=temp_db,
        )
        assert result.risk_level == "CRITICAL"
        assert result.card_auto_blocked is True
        card = crud.get_card(card_id, db_path=temp_db)
        assert card["status"] == "blocked"

    def test_auto_block_is_audit_logged(self, temp_db, trained_model, customer_and_card):
        customer_id, card_id = customer_and_card
        fd.process_transaction(
            customer_id=customer_id, card_id=card_id, **FRAUD_PATTERN, db_path=temp_db,
        )
        logs = crud.list_audit_logs(db_path=temp_db)
        auto_block_logs = [l for l in logs if l["action"] == "AUTO_BLOCK_CARD"]
        assert len(auto_block_logs) == 1
        assert auto_block_logs[0]["old_value"] == "active"
        assert auto_block_logs[0]["new_value"] == "blocked"

    def test_already_blocked_card_not_double_logged(self, temp_db, trained_model, customer_and_card):
        customer_id, card_id = customer_and_card
        crud.update_card_status(card_id, "blocked", db_path=temp_db)
        fd.process_transaction(
            customer_id=customer_id, card_id=card_id, **FRAUD_PATTERN, db_path=temp_db,
        )
        logs = crud.list_audit_logs(db_path=temp_db)
        assert len([l for l in logs if l["action"] == "AUTO_BLOCK_CARD"]) == 0

    def test_non_critical_transaction_does_not_block_card(self, temp_db, trained_model, customer_and_card):
        customer_id, card_id = customer_and_card
        lenient = RiskThresholds(low_max=0.97, medium_max=0.98, high_max=0.99)
        result = fd.process_transaction(
            customer_id=customer_id, card_id=card_id, amount=1000,
            transaction_time="2026-02-01 12:00:00", merchant_category="Grocery",
            location="Kathmandu", transaction_type="POS", device="Mobile App",
            thresholds=lenient, db_path=temp_db,
        )
        assert result.card_auto_blocked is False
        card = crud.get_card(card_id, db_path=temp_db)
        assert card["status"] == "active"


class TestAutoUnblockOnFalsePositive:
    def test_false_positive_unblocks_card(self, temp_db, trained_model, customer_and_card, admin):
        customer_id, card_id = customer_and_card
        result = fd.process_transaction(
            customer_id=customer_id, card_id=card_id, **FRAUD_PATTERN, db_path=temp_db,
        )
        assert crud.get_card(card_id, db_path=temp_db)["status"] == "blocked"

        inv.open_investigation(result.fraud_case_id, admin, db_path=temp_db)
        inv.mark_false_positive(
            result.fraud_case_id, admin, "Customer confirmed this was legitimate", db_path=temp_db
        )

        card = crud.get_card(card_id, db_path=temp_db)
        assert card["status"] == "active"

        logs = crud.list_audit_logs(db_path=temp_db)
        unblock_logs = [l for l in logs if l["action"] == "AUTO_UNBLOCK_CARD"]
        assert len(unblock_logs) == 1
        assert unblock_logs[0]["old_value"] == "blocked"
        assert unblock_logs[0]["new_value"] == "active"

    def test_confirmed_fraud_leaves_card_blocked(self, temp_db, trained_model, customer_and_card, admin):
        customer_id, card_id = customer_and_card
        result = fd.process_transaction(
            customer_id=customer_id, card_id=card_id, **FRAUD_PATTERN, db_path=temp_db,
        )
        inv.open_investigation(result.fraud_case_id, admin, db_path=temp_db)
        inv.confirm_fraud(result.fraud_case_id, admin, "Verified unauthorized with customer", db_path=temp_db)

        card = crud.get_card(card_id, db_path=temp_db)
        assert card["status"] == "blocked"


class TestExplanationFormat:
    def test_reasons_include_ml_and_rule_engine_breakdown(self, temp_db, trained_model, customer_and_card):
        customer_id, card_id = customer_and_card
        result = fd.process_transaction(
            customer_id=customer_id, card_id=card_id, amount=1000,
            transaction_time="2026-02-01 12:00:00", merchant_category="Grocery",
            location="Kathmandu", transaction_type="POS", device="Mobile App",
            db_path=temp_db,
        )
        assert any(r.startswith("ML Model") for r in result.reasons)
        assert any(r.startswith("Rule Engine") for r in result.reasons)

    def test_flagged_reasons_carry_category_and_severity_label(
        self, temp_db, trained_model, customer_and_card
    ):
        customer_id, card_id = customer_and_card
        for i in range(6):
            fd.process_transaction(
                customer_id=customer_id, card_id=card_id, amount=1000,
                transaction_time=f"2026-02-{i + 1:02d} 12:00:00", merchant_category="Grocery",
                location="Kathmandu", transaction_type="POS", device="Mobile App", db_path=temp_db,
            )
        result = fd.process_transaction(
            customer_id=customer_id, card_id=card_id, amount=500000,
            transaction_time="2026-02-10 12:00:00", merchant_category="Grocery",
            location="Kathmandu", transaction_type="POS", device="Mobile App", db_path=temp_db,
        )
        amount_reasons = [r for r in result.reasons if r.startswith("Amount anomaly")]
        assert len(amount_reasons) == 1
        assert "(" in amount_reasons[0] and ")" in amount_reasons[0]  # severity in parentheses
