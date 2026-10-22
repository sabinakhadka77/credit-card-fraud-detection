"""
tests/test_feedback.py

Doc item 8: comparing model_prediction (snapshotted when a fraud case is
opened) against actual_outcome (set once an investigator resolves the
case) -- src/evaluation/feedback.py.
"""

from __future__ import annotations

import pytest

from src.database import crud
from src.detection import investigation as inv
from src.evaluation.feedback import compute_feedback_summary

pytestmark = pytest.mark.investigation


@pytest.fixture
def admin(temp_db):
    crud.create_user("officer1", "hashed:pw", role="admin", db_path=temp_db)
    return "officer1"


@pytest.fixture
def customer(temp_db):
    crud.create_customer("CUST001", "Ram Sharma", db_path=temp_db)
    crud.create_card("CARD001", "CUST001", "4521", "Visa Debit", db_path=temp_db)
    return "CUST001"


def _open_case(temp_db, customer_id, txn_id, model_prediction):
    crud.create_transaction(
        transaction_id=txn_id, customer_id=customer_id, card_id="CARD001",
        amount=90000, transaction_time="2026-08-15 02:00:00", merchant="Shop",
        merchant_category="Electronics", location="Unknown", transaction_type="Online",
        device="Web Browser", status="ALERT", db_path=temp_db,
    )
    return crud.create_fraud_case(
        transaction_id=txn_id, customer_id=customer_id, fraud_probability=0.9,
        risk_level="CRITICAL", model_prediction=model_prediction, db_path=temp_db,
    )


class TestFeedbackSummary:
    def test_no_resolved_cases_gives_empty_summary(self, temp_db):
        summary = compute_feedback_summary(db_path=temp_db)
        assert summary.total_investigated == 0
        assert summary.agreement_rate == 0.0

    def test_model_correct_prediction_counts_as_agreement(self, temp_db, admin, customer):
        case_id = _open_case(temp_db, customer, "TXN0001", model_prediction=1)
        inv.open_investigation(case_id, admin, db_path=temp_db)
        inv.confirm_fraud(case_id, admin, "Verified with customer, unauthorized", db_path=temp_db)
        inv.resolve_case(case_id, admin, "Card blocked, case closed", db_path=temp_db)

        summary = compute_feedback_summary(db_path=temp_db)
        assert summary.total_investigated == 1
        assert summary.agreements == 1
        assert summary.disagreements == 0
        assert summary.confirmed_fraud_count == 1
        assert summary.agreement_rate == 1.0

    def test_model_missed_fraud_counts_as_disagreement(self, temp_db, admin, customer):
        # Model said "not fraud" (0) but a customer report led to a confirmed-fraud verdict.
        case_id = _open_case(temp_db, customer, "TXN0002", model_prediction=0)
        inv.open_investigation(case_id, admin, db_path=temp_db)
        inv.confirm_fraud(case_id, admin, "Customer confirmed unauthorized use", db_path=temp_db)

        summary = compute_feedback_summary(db_path=temp_db)
        assert summary.disagreements == 1
        assert summary.model_missed_fraud == 1
        assert summary.agreement_rate == 0.0

    def test_model_false_alarm_counts_as_disagreement(self, temp_db, admin, customer):
        case_id = _open_case(temp_db, customer, "TXN0003", model_prediction=1)
        inv.open_investigation(case_id, admin, db_path=temp_db)
        inv.mark_false_positive(case_id, admin, "Customer confirmed this was legitimate", db_path=temp_db)

        summary = compute_feedback_summary(db_path=temp_db)
        assert summary.disagreements == 1
        assert summary.model_false_alarm == 1
        assert summary.false_positive_count == 1

    def test_pending_cases_are_excluded(self, temp_db, customer):
        _open_case(temp_db, customer, "TXN0004", model_prediction=1)
        summary = compute_feedback_summary(db_path=temp_db)
        assert summary.total_investigated == 0

    def test_customer_reported_case_with_no_prior_model_prediction(self, temp_db, admin, customer):
        case_id = _open_case(temp_db, customer, "TXN0005", model_prediction=None)
        inv.open_investigation(case_id, admin, db_path=temp_db)
        inv.confirm_fraud(case_id, admin, "Confirmed via customer report", db_path=temp_db)

        summary = compute_feedback_summary(db_path=temp_db)
        assert summary.confirmed_fraud_count == 1
        assert summary.agreements == 0
        assert summary.disagreements == 0  # nothing to compare -- excluded, not counted as wrong
