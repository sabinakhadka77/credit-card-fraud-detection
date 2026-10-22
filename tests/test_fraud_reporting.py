"""
tests/test_fraud_reporting.py

Doc item 7: customer "Report Unauthorized Transaction" workflow
(src/detection/investigation.report_transaction_as_fraud).

Covers:
  * a customer reporting their own transaction opens a Pending case with
    source='CUSTOMER_REPORTED' and marks the transaction CUSTOMER_REPORTED
  * a customer cannot report someone else's transaction
  * an admin/unknown user cannot use the customer-reporting path
  * reporting a transaction that already has an open (ML-generated) case
    adds a note instead of opening a duplicate case
  * a blank reason is rejected
"""

from __future__ import annotations

import pytest

from src.database import crud
from src.detection import investigation as inv

pytestmark = pytest.mark.investigation


@pytest.fixture
def two_customers(temp_db):
    crud.create_customer("CUST001", "Ram Sharma", db_path=temp_db)
    crud.create_user("ram", "hashed:pw", role="customer", customer_id="CUST001", db_path=temp_db)
    crud.create_card("CARD001", "CUST001", "4521", "Visa Debit", db_path=temp_db)

    crud.create_customer("CUST002", "Sita Gurung", db_path=temp_db)
    crud.create_user("sita", "hashed:pw", role="customer", customer_id="CUST002", db_path=temp_db)
    crud.create_card("CARD002", "CUST002", "9911", "Visa Debit", db_path=temp_db)

    crud.create_user("officer1", "hashed:pw", role="admin", db_path=temp_db)

    crud.create_transaction(
        transaction_id="TXN00001", customer_id="CUST001", card_id="CARD001",
        amount=45000, transaction_time="2026-08-15 10:00:00", merchant="Electronics Store",
        merchant_category="Electronics", location="Kathmandu", transaction_type="Online",
        device="Web Browser", status="APPROVED", db_path=temp_db,
    )
    return temp_db


class TestReportOwnTransaction:
    def test_opens_pending_case_with_customer_reported_source(self, two_customers):
        case = inv.report_transaction_as_fraud(
            "TXN00001", "ram", "I did not make this transaction", db_path=two_customers
        )
        assert case["status"] == inv.STATUS_PENDING
        assert case["source"] == "CUSTOMER_REPORTED"
        assert "I did not make this transaction" in case["reasons"][0]

    def test_marks_transaction_customer_reported(self, two_customers):
        inv.report_transaction_as_fraud("TXN00001", "ram", "Not me", db_path=two_customers)
        txn = crud.get_transaction("TXN00001", db_path=two_customers)
        assert txn["status"] == "CUSTOMER_REPORTED"

    def test_writes_audit_log(self, two_customers):
        inv.report_transaction_as_fraud("TXN00001", "ram", "Not me", db_path=two_customers)
        logs = crud.list_audit_logs(username="ram", db_path=two_customers)
        assert any(l["action"] == "CUSTOMER_REPORTED_TRANSACTION" for l in logs)


class TestAuthorizationEnforced:
    def test_cannot_report_someone_elses_transaction(self, two_customers):
        with pytest.raises(inv.ReportNotAuthorizedError):
            inv.report_transaction_as_fraud("TXN00001", "sita", "Not mine", db_path=two_customers)

    def test_admin_cannot_use_customer_reporting_path(self, two_customers):
        with pytest.raises(inv.ReportNotAuthorizedError):
            inv.report_transaction_as_fraud("TXN00001", "officer1", "test", db_path=two_customers)

    def test_unknown_user_rejected(self, two_customers):
        with pytest.raises(inv.ReportNotAuthorizedError):
            inv.report_transaction_as_fraud("TXN00001", "ghost", "test", db_path=two_customers)

    def test_unknown_transaction_rejected(self, two_customers):
        with pytest.raises(inv.TransactionNotFoundError):
            inv.report_transaction_as_fraud("TXN_NOPE", "ram", "test", db_path=two_customers)

    def test_blank_reason_rejected(self, two_customers):
        with pytest.raises(inv.EmptyNoteError):
            inv.report_transaction_as_fraud("TXN00001", "ram", "   ", db_path=two_customers)


class TestDuplicateReporting:
    def test_report_on_existing_open_case_adds_note_not_new_case(self, two_customers):
        existing_case_id = crud.create_fraud_case(
            transaction_id="TXN00001", customer_id="CUST001",
            fraud_probability=0.9, risk_level="HIGH", db_path=two_customers,
        )
        result = inv.report_transaction_as_fraud(
            "TXN00001", "ram", "Definitely not me", db_path=two_customers
        )
        assert result["case_id"] == existing_case_id
        all_cases = crud.list_fraud_cases(customer_id="CUST001", db_path=two_customers)
        matching = [c for c in all_cases if c["transaction_id"] == "TXN00001"]
        assert len(matching) == 1

        notes = crud.list_notes_for_case(existing_case_id, db_path=two_customers)
        assert any("Definitely not me" in n["note_text"] for n in notes)
