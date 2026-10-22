"""
tests/test_investigation_ui.py

The Fraud Investigation screen must show the SPECIFIC reasons a transaction
was flagged (location, velocity/spending frequency, amount, device, etc. —
never just the raw model probability), and must let an investigator send
those reasons to the customer as a simulated alert, independent of the
case's status-transition buttons.
"""

import os

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import pytest

from src.database import crud
from src.session.session_manager import SessionManager
from src.utils.security import hash_password

pytestmark = pytest.mark.gui

REASONS = [
    "ML Model (Random Forest): 81.0% fraud probability (flags as likely fraud)",
    "Rule Engine: 2 rule(s) triggered (+20 points toward risk score, capped)",
    "Location anomaly (Medium): transaction from an unfamiliar city (Pokhara)",
    "Velocity anomaly (High): 6 transactions in the last 24h, above this customer's normal pattern",
]


@pytest.fixture
def app():
    from PySide6.QtWidgets import QApplication

    return QApplication.instance() or QApplication([])


@pytest.fixture
def case_setup(temp_db):
    crud.create_user("admin1", hash_password("Admin@123x"), role="admin", db_path=temp_db)
    crud.create_customer("CUST001", "Test Customer", "test@example.com", "9800000000",
                         "Kathmandu", "****1234", db_path=temp_db)
    crud.create_card("CARD001", "CUST001", "1234", "visa", "active", db_path=temp_db)
    crud.create_transaction(
        transaction_id="TXN0001", customer_id="CUST001", card_id="CARD001", amount=50000,
        transaction_time="2026-09-26 12:00:00", merchant="Test Merchant",
        merchant_category="Electronics", location="Pokhara", transaction_type="Online",
        device="Unknown Device", status="ALERT", db_path=temp_db,
    )
    case_id = crud.create_fraud_case(
        transaction_id="TXN0001", customer_id="CUST001", fraud_probability=0.81,
        risk_level="HIGH", status="Pending", source="ML_DETECTED", reasons=REASONS,
        model_prediction=1, db_path=temp_db,
    )
    SessionManager.login(crud.get_user_by_username("admin1", db_path=temp_db))
    yield case_id
    SessionManager.logout()


class TestReasonsShown:
    def test_the_specific_rule_reasons_are_displayed_not_just_a_probability(self, app, temp_db, case_setup):
        import ui.investigation as ui_inv

        page = ui_inv.create_page(session=SessionManager.current(), db_path=temp_db)
        page.case_list.setCurrentRow(0)
        text = page.reasons_view.text()
        assert "Location anomaly" in text
        assert "Velocity anomaly" in text
        assert "unfamiliar city" in text

    def test_alert_button_disabled_until_a_case_is_selected(self, app, temp_db, case_setup):
        import ui.investigation as ui_inv

        page = ui_inv.create_page(session=SessionManager.current(), db_path=temp_db)
        assert page.alert_customer_btn.isEnabled() is False
        page.case_list.setCurrentRow(0)
        assert page.alert_customer_btn.isEnabled() is True


class TestAlertCustomerButton:
    def test_clicking_alert_records_a_permanent_case_note_with_the_reasons(self, app, temp_db, case_setup, monkeypatch):
        import ui.investigation as ui_inv
        from PySide6.QtWidgets import QMessageBox

        case_id = case_setup
        page = ui_inv.create_page(session=SessionManager.current(), db_path=temp_db)
        page.case_list.setCurrentRow(0)

        captured = {}
        monkeypatch.setattr(QMessageBox, "information", staticmethod(
            lambda parent, title, text: captured.update(title=title, text=text)
        ))
        page._alert_customer()

        assert "Simulated" in captured["title"]
        assert "Location anomaly" in captured["text"]

        notes = crud.list_notes_for_case(case_id, db_path=temp_db)
        assert any("Customer Alert" in n["note_text"] and "Location anomaly" in n["note_text"] for n in notes)

    def test_alert_works_regardless_of_case_status(self, app, temp_db, case_setup, monkeypatch):
        """Alerting the customer is independent of the confirm/false-positive
        workflow -- an investigator should be able to warn the customer while
        still reviewing, not only after a final verdict."""
        import ui.investigation as ui_inv
        from PySide6.QtWidgets import QMessageBox

        monkeypatch.setattr(QMessageBox, "information", staticmethod(lambda *a, **k: None))

        case_id = case_setup
        page = ui_inv.create_page(session=SessionManager.current(), db_path=temp_db)
        page.case_list.setCurrentRow(0)
        assert page.alert_customer_btn.isEnabled()  # status is still "Pending"
        page._alert_customer()
        notes_before = len(crud.list_notes_for_case(case_id, db_path=temp_db))
        assert notes_before >= 1
