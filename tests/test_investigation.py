"""
tests/test_investigation.py

Section 38 / Phase 9: the fraud case investigation workflow
(src/detection/investigation.py) sitting on top of fraud_cases /
fraud_case_notes.

Covers:
  * a fraud case opened by the detection engine starts life as 'Pending'
  * the legal status path: Pending -> Under Review -> Confirmed Fraud /
    False Positive -> Resolved
  * illegal transitions (skipping review, moving a terminal case, going
    backwards) are rejected with a clear error and change nothing
  * every note and every status change is recorded in fraud_case_notes,
    timestamped and attributed to the investigator -- never overwritten
  * investigation actions require an active admin user, not a bare string
    (Section 9/28) -- a customer or unknown username is rejected
  * get_case_detail() aggregates the case, transaction, customer,
    predictions, notes, and the customer's recent transaction history in
    one call (Section 28)

Uses a temp DB (Section 38), following the same fixture pattern as
tests/test_detection.py.
"""

from __future__ import annotations

import pytest

from src.database import crud
from src.detection import investigation as inv

pytestmark = pytest.mark.investigation


# ---------------------------------------------------------------------------
# Fixtures: a customer, a flagged transaction, an open fraud case, and both
# an admin (investigator) and a customer user for authorization tests.
# ---------------------------------------------------------------------------

@pytest.fixture
def admin_user(temp_db):
    crud.create_user("officer1", "hashed:pw", role="admin", db_path=temp_db)
    return "officer1"


@pytest.fixture
def inactive_admin_user(temp_db):
    crud.create_user("officer_disabled", "hashed:pw", role="admin", status="inactive", db_path=temp_db)
    return "officer_disabled"


@pytest.fixture
def customer_user_and_record(temp_db):
    crud.create_customer("CUST001", "Ram Sharma", db_path=temp_db)
    crud.create_user("ram", "hashed:pw", role="customer", customer_id="CUST001", db_path=temp_db)
    return "ram", "CUST001"


@pytest.fixture
def open_case(temp_db, customer_user_and_record):
    _, customer_id = customer_user_and_record
    crud.create_card("CARD001", customer_id, "4521", "Visa Debit", db_path=temp_db)
    crud.create_transaction(
        transaction_id="TXN00001",
        customer_id=customer_id,
        card_id="CARD001",
        amount=185000,
        transaction_time="2026-08-15 02:00:00",
        merchant="Unknown Electronics",
        merchant_category="Electronics",
        location="Unknown Foreign City",
        transaction_type="Online",
        device="Web Browser",
        status="ALERT",
        db_path=temp_db,
    )
    crud.create_fraud_prediction(
        transaction_id="TXN00001",
        model_name="random_forest",
        prediction=1,
        fraud_probability=0.97,
        risk_level="CRITICAL",
        db_path=temp_db,
    )
    case_id = crud.create_fraud_case(
        transaction_id="TXN00001",
        customer_id=customer_id,
        fraud_probability=0.97,
        risk_level="CRITICAL",
        db_path=temp_db,
    )
    return case_id


# ---------------------------------------------------------------------------
# New case starts life correctly
# ---------------------------------------------------------------------------

class TestCaseCreation:
    def test_new_case_starts_pending(self, temp_db, open_case):
        case = crud.get_fraud_case(open_case, db_path=temp_db)
        assert case["status"] == inv.STATUS_PENDING

    def test_allowed_next_statuses_from_pending_is_under_review_only(self, temp_db, open_case):
        assert inv.allowed_next_statuses(inv.STATUS_PENDING) == (inv.STATUS_UNDER_REVIEW,)


# ---------------------------------------------------------------------------
# The legal path
# ---------------------------------------------------------------------------

class TestLegalTransitions:
    def test_full_lifecycle_pending_to_resolved(self, temp_db, open_case, admin_user):
        case = inv.open_investigation(open_case, admin_user, db_path=temp_db)
        assert case["status"] == inv.STATUS_UNDER_REVIEW

        case = inv.confirm_fraud(open_case, admin_user, "Customer confirmed they did not make this purchase.", db_path=temp_db)
        assert case["status"] == inv.STATUS_CONFIRMED_FRAUD

        case = inv.resolve_case(open_case, admin_user, "Card blocked, customer refunded, case closed.", db_path=temp_db)
        assert case["status"] == inv.STATUS_RESOLVED

    def test_false_positive_path(self, temp_db, open_case, admin_user):
        inv.open_investigation(open_case, admin_user, db_path=temp_db)
        case = inv.mark_false_positive(
            open_case, admin_user, "Customer confirmed this was a legitimate overseas purchase.", db_path=temp_db
        )
        assert case["status"] == inv.STATUS_FALSE_POSITIVE

        case = inv.resolve_case(open_case, admin_user, "No further action needed.", db_path=temp_db)
        assert case["status"] == inv.STATUS_RESOLVED


# ---------------------------------------------------------------------------
# Illegal transitions are rejected and change nothing
# ---------------------------------------------------------------------------

class TestIllegalTransitions:
    def test_cannot_skip_review(self, temp_db, open_case, admin_user):
        with pytest.raises(inv.InvalidStatusTransitionError):
            inv.confirm_fraud(open_case, admin_user, "skipping ahead", db_path=temp_db)
        case = crud.get_fraud_case(open_case, db_path=temp_db)
        assert case["status"] == inv.STATUS_PENDING  # nothing changed

    def test_cannot_go_backwards(self, temp_db, open_case, admin_user):
        inv.open_investigation(open_case, admin_user, db_path=temp_db)
        inv.confirm_fraud(open_case, admin_user, "confirmed", db_path=temp_db)
        with pytest.raises(inv.InvalidStatusTransitionError):
            inv.transition_status(open_case, inv.STATUS_PENDING, admin_user, db_path=temp_db)

    def test_cannot_change_a_resolved_case(self, temp_db, open_case, admin_user):
        inv.open_investigation(open_case, admin_user, db_path=temp_db)
        inv.confirm_fraud(open_case, admin_user, "confirmed", db_path=temp_db)
        inv.resolve_case(open_case, admin_user, "closed", db_path=temp_db)

        with pytest.raises(inv.InvalidStatusTransitionError, match="terminal"):
            inv.transition_status(open_case, inv.STATUS_UNDER_REVIEW, admin_user, db_path=temp_db)

    def test_confirm_fraud_requires_a_reason(self, temp_db, open_case, admin_user):
        inv.open_investigation(open_case, admin_user, db_path=temp_db)
        with pytest.raises(inv.EmptyNoteError):
            inv.confirm_fraud(open_case, admin_user, "   ", db_path=temp_db)

    def test_transition_on_unknown_case_raises(self, temp_db, admin_user):
        with pytest.raises(inv.CaseNotFoundError):
            inv.open_investigation(9999, admin_user, db_path=temp_db)


# ---------------------------------------------------------------------------
# Authorization: investigation is admin-only (Section 9/28)
# ---------------------------------------------------------------------------

class TestAuthorization:
    def test_customer_cannot_investigate(self, temp_db, open_case, customer_user_and_record):
        customer_username, _ = customer_user_and_record
        with pytest.raises(inv.InvestigatorNotAuthorizedError):
            inv.open_investigation(open_case, customer_username, db_path=temp_db)

    def test_unknown_username_rejected(self, temp_db, open_case):
        with pytest.raises(inv.InvestigatorNotAuthorizedError):
            inv.open_investigation(open_case, "nobody", db_path=temp_db)

    def test_inactive_admin_rejected(self, temp_db, open_case, inactive_admin_user):
        with pytest.raises(inv.InvestigatorNotAuthorizedError):
            inv.open_investigation(open_case, inactive_admin_user, db_path=temp_db)

    def test_blank_username_rejected(self, temp_db, open_case):
        with pytest.raises(inv.InvestigatorNotAuthorizedError):
            inv.open_investigation(open_case, "", db_path=temp_db)

    def test_authorization_checked_before_any_write(self, temp_db, open_case):
        # An unauthorized attempt must not partially mutate the case.
        with pytest.raises(inv.InvestigatorNotAuthorizedError):
            inv.open_investigation(open_case, "nobody", db_path=temp_db)
        case = crud.get_fraud_case(open_case, db_path=temp_db)
        assert case["status"] == inv.STATUS_PENDING
        assert crud.list_notes_for_case(open_case, db_path=temp_db) == []


# ---------------------------------------------------------------------------
# Notes: timestamped, attributed, append-only audit trail (Section 10/28)
# ---------------------------------------------------------------------------

class TestNotesAuditTrail:
    def test_add_note_does_not_change_status(self, temp_db, open_case, admin_user):
        inv.add_note(open_case, admin_user, "Reviewing customer's spending pattern.", db_path=temp_db)
        case = crud.get_fraud_case(open_case, db_path=temp_db)
        assert case["status"] == inv.STATUS_PENDING

    def test_empty_note_rejected(self, temp_db, open_case, admin_user):
        with pytest.raises(inv.EmptyNoteError):
            inv.add_note(open_case, admin_user, "   ", db_path=temp_db)

    def test_notes_accumulate_and_are_attributed(self, temp_db, open_case, admin_user):
        crud.create_user("officer2", "hashed:pw", role="admin", db_path=temp_db)

        inv.add_note(open_case, admin_user, "First look: amount is way outside normal range.", db_path=temp_db)
        inv.open_investigation(open_case, admin_user, db_path=temp_db)          # +1 audit note
        inv.add_note(open_case, "officer2", "Called the customer, no answer yet.", db_path=temp_db)
        inv.confirm_fraud(open_case, "officer2", "Customer confirmed unauthorized use.", db_path=temp_db)  # +1

        notes = crud.list_notes_for_case(open_case, db_path=temp_db)
        assert len(notes) == 4  # nothing overwritten -- every action appended a row
        assert [n["investigator_username"] for n in notes] == [
            admin_user, admin_user, "officer2", "officer2",
        ]
        # Chronological order preserved.
        timestamps = [n["created_at"] for n in notes]
        assert timestamps == sorted(timestamps)

    def test_status_change_note_documents_the_transition(self, temp_db, open_case, admin_user):
        inv.open_investigation(open_case, admin_user, db_path=temp_db)
        notes = crud.list_notes_for_case(open_case, db_path=temp_db)
        assert "Pending -> Under Review" in notes[-1]["note_text"]


# ---------------------------------------------------------------------------
# Aggregated case detail (Section 28)
# ---------------------------------------------------------------------------

class TestCaseDetail:
    def test_get_case_detail_aggregates_everything(self, temp_db, open_case, admin_user):
        inv.add_note(open_case, admin_user, "Investigating.", db_path=temp_db)

        detail = inv.get_case_detail(open_case, db_path=temp_db)

        assert detail.case["case_id"] == open_case
        assert detail.transaction["transaction_id"] == "TXN00001"
        assert detail.customer["full_name"] == "Ram Sharma"
        assert len(detail.predictions) == 1
        assert detail.predictions[0]["risk_level"] == "CRITICAL"
        assert detail.latest_prediction["risk_level"] == "CRITICAL"
        assert len(detail.notes) == 1
        assert any(t["transaction_id"] == "TXN00001" for t in detail.customer_recent_transactions)

    def test_get_case_detail_unknown_case_raises(self, temp_db):
        with pytest.raises(inv.CaseNotFoundError):
            inv.get_case_detail(12345, db_path=temp_db)


# ---------------------------------------------------------------------------
# Case list enrichment (Section 7: names, not bare ids)
# ---------------------------------------------------------------------------

class TestListCases:
    def test_list_cases_shows_customer_name_and_amount(self, temp_db, open_case):
        cases = inv.list_cases(db_path=temp_db)
        assert len(cases) == 1
        assert cases[0]["customer_name"] == "Ram Sharma"
        assert cases[0]["transaction_amount"] == 185000

    def test_list_cases_filters_by_status(self, temp_db, open_case, admin_user):
        assert len(inv.list_cases(status=inv.STATUS_PENDING, db_path=temp_db)) == 1
        assert len(inv.list_cases(status=inv.STATUS_UNDER_REVIEW, db_path=temp_db)) == 0

        inv.open_investigation(open_case, admin_user, db_path=temp_db)

        assert len(inv.list_cases(status=inv.STATUS_PENDING, db_path=temp_db)) == 0
        assert len(inv.list_cases(status=inv.STATUS_UNDER_REVIEW, db_path=temp_db)) == 1


# ---------------------------------------------------------------------------
# Customer alerts (notify_customer): the SPECIFIC reasons a transaction was
# flagged -- not just the model's probability -- delivered to the customer
# (simulated -- no real SMS/email gateway) and permanently recorded as a
# case note and an audit log entry.
# ---------------------------------------------------------------------------

REASONS = [
    "Behavioral (High): amount is 6.1x this customer's typical spend",
    "Location (Medium): transaction is 820km from the customer's usual area",
    "Velocity (Medium): 5 transactions in the last hour",
]


@pytest.fixture
def case_with_reasons(temp_db):
    crud.create_customer("CUST002", "Sita Rai", email="sita@example.com", phone="9800000000", db_path=temp_db)
    crud.create_user("sita", "hashed:pw", role="customer", customer_id="CUST002", db_path=temp_db)
    crud.create_card("CARD002", "CUST002", "7788", "Visa Debit", db_path=temp_db)
    crud.create_transaction(
        transaction_id="TXN00002", customer_id="CUST002", card_id="CARD002", amount=92000,
        transaction_time="2026-08-16 03:00:00", merchant="Foreign Electronics",
        merchant_category="Electronics", location="Unknown City", transaction_type="Online",
        device="Web Browser", status="ALERT", db_path=temp_db,
    )
    case_id = crud.create_fraud_case(
        transaction_id="TXN00002", customer_id="CUST002", fraud_probability=0.91,
        risk_level="CRITICAL", reasons=REASONS, db_path=temp_db,
    )
    return case_id


@pytest.fixture
def case_without_contact_info(temp_db):
    crud.create_customer("CUST003", "Anon Customer", db_path=temp_db)  # no email, no phone
    crud.create_user("anon", "hashed:pw", role="customer", customer_id="CUST003", db_path=temp_db)
    crud.create_card("CARD003", "CUST003", "1122", "Visa Debit", db_path=temp_db)
    crud.create_transaction(
        transaction_id="TXN00003", customer_id="CUST003", card_id="CARD003", amount=5000,
        transaction_time="2026-08-16 03:00:00", merchant="Local Shop", merchant_category="Grocery",
        location="Kathmandu", transaction_type="POS", device="Card Terminal", status="ALERT", db_path=temp_db,
    )
    return crud.create_fraud_case(
        transaction_id="TXN00003", customer_id="CUST003", fraud_probability=0.6,
        risk_level="HIGH", reasons=[], db_path=temp_db,
    )


class TestComposeCustomerAlertMessage:
    def test_message_includes_every_specific_reason_not_just_probability(self, temp_db, case_with_reasons):
        detail = inv.get_case_detail(case_with_reasons, db_path=temp_db)
        message = inv.compose_customer_alert_message(detail)
        for reason in REASONS:
            assert reason in message
        assert "TXN00002" in message
        assert "92,000.00" in message or "92000" in message  # amount is present in some format

    def test_message_notes_when_no_reasons_were_recorded(self, temp_db, case_without_contact_info):
        detail = inv.get_case_detail(case_without_contact_info, db_path=temp_db)
        message = inv.compose_customer_alert_message(detail)
        assert "No specific rule reasons" in message


class TestNotifyCustomer:
    def test_notify_prefers_email_when_available(self, temp_db, case_with_reasons, admin_user):
        result = inv.notify_customer(case_with_reasons, admin_user, db_path=temp_db)
        assert result["channel"] == "email"
        assert result["destination"] == "sita@example.com"
        for reason in REASONS:
            assert reason in result["message"]

    def test_notify_falls_back_to_sms_without_email(self, temp_db, admin_user):
        crud.create_customer("CUST004", "Phone Only", phone="9811111111", db_path=temp_db)
        crud.create_card("CARD004", "CUST004", "3344", "Visa Debit", db_path=temp_db)
        crud.create_transaction(
            transaction_id="TXN00004", customer_id="CUST004", card_id="CARD004", amount=8000,
            transaction_time="2026-08-16 04:00:00", merchant="Shop", merchant_category="Grocery",
            location="Pokhara", transaction_type="POS", device="Card Terminal", status="ALERT", db_path=temp_db,
        )
        case_id = crud.create_fraud_case(
            transaction_id="TXN00004", customer_id="CUST004", fraud_probability=0.5,
            risk_level="HIGH", reasons=["Velocity (Low): 3 transactions in the last hour"], db_path=temp_db,
        )
        result = inv.notify_customer(case_id, admin_user, db_path=temp_db)
        assert result["channel"] == "SMS"
        assert result["destination"] == "9811111111"

    def test_notify_reports_no_contact_info_without_failing(self, temp_db, case_without_contact_info, admin_user):
        result = inv.notify_customer(case_without_contact_info, admin_user, db_path=temp_db)
        assert result["channel"] == "no contact info on file"
        assert result["destination"] == "unknown"

    def test_notify_writes_a_case_note_with_the_full_message(self, temp_db, case_with_reasons, admin_user):
        result = inv.notify_customer(case_with_reasons, admin_user, db_path=temp_db)
        notes = crud.list_notes_for_case(case_with_reasons, db_path=temp_db)
        assert len(notes) == 1
        assert notes[0]["investigator_username"] == admin_user
        assert "[Customer Alert" in notes[0]["note_text"]
        for reason in REASONS:
            assert reason in notes[0]["note_text"]
        assert result["message"] in notes[0]["note_text"]

    def test_notify_does_not_change_case_status(self, temp_db, case_with_reasons, admin_user):
        before = crud.get_fraud_case(case_with_reasons, db_path=temp_db)["status"]
        inv.notify_customer(case_with_reasons, admin_user, db_path=temp_db)
        after = crud.get_fraud_case(case_with_reasons, db_path=temp_db)["status"]
        assert before == after == inv.STATUS_PENDING

    def test_notify_requires_a_real_active_admin(self, temp_db, case_with_reasons, customer_user_and_record):
        customer_username, _ = customer_user_and_record
        with pytest.raises(inv.InvestigatorNotAuthorizedError):
            inv.notify_customer(case_with_reasons, customer_username, db_path=temp_db)
        with pytest.raises(inv.InvestigatorNotAuthorizedError):
            inv.notify_customer(case_with_reasons, "no_such_user", db_path=temp_db)

    def test_notify_unknown_case_raises(self, temp_db, admin_user):
        with pytest.raises(inv.CaseNotFoundError):
            inv.notify_customer(99999, admin_user, db_path=temp_db)

    def test_notify_can_be_repeated_and_each_call_is_recorded(self, temp_db, case_with_reasons, admin_user):
        inv.notify_customer(case_with_reasons, admin_user, db_path=temp_db)
        inv.notify_customer(case_with_reasons, admin_user, db_path=temp_db)
        notes = crud.list_notes_for_case(case_with_reasons, db_path=temp_db)
        assert len(notes) == 2
