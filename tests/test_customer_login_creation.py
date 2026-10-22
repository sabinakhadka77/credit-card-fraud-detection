"""
tests/test_customer_login_creation.py

Admin creates a customer's login from the Customers screen. Covers the rules
(unique username, one login per customer, hashed + forced password change), the
dialog/button in the GUI, and the end-to-end result: that customer can sign in
and sees ONLY their own transactions.
"""

import os
from datetime import date

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import pytest

from src.database import crud
from src.session.customer_accounts import CustomerLoginError, create_customer_login
from src.session.session_manager import SessionManager
from src.utils.security import generate_temp_password, verify_password

pytestmark = pytest.mark.gui


@pytest.fixture(autouse=True)
def _clean_session():
    SessionManager.logout()
    yield
    SessionManager.logout()


TODAY = date.today().strftime("%Y-%m-%d")   # the Transactions screen defaults to the current month


@pytest.fixture
def db(temp_db):
    crud.create_customer("C001", "Asha Rai", db_path=temp_db)
    crud.create_customer("C002", "Bikash Thapa", db_path=temp_db)
    for cust, card in (("C001", "CARD1"), ("C002", "CARD2")):
        crud.create_card(card, cust, "1111", "credit", db_path=temp_db)
    crud.create_transaction("T-A1", "C001", "CARD1", 10.0, f"{TODAY} 10:00:00", merchant="Mine1", db_path=temp_db)
    crud.create_transaction("T-A2", "C001", "CARD1", 20.0, f"{TODAY} 10:00:00", merchant="Mine2", db_path=temp_db)
    crud.create_transaction("T-B1", "C002", "CARD2", 99.0, f"{TODAY} 10:00:00", merchant="NotMine", db_path=temp_db)
    return temp_db


class TestRules:
    def test_creates_hashed_login_that_forces_password_change(self, db):
        create_customer_login("C001", "asha", "Temp1234", created_by="admin", db_path=db)
        user = crud.get_user_by_username("asha", db_path=db)
        assert user["role"] == "customer" and user["customer_id"] == "C001"
        assert user["must_change_password"] == 1
        assert user["password_hash"] != "Temp1234" and verify_password("Temp1234", user["password_hash"])

    def test_audit_log_written_without_the_password(self, db):
        create_customer_login("C001", "asha", "Temp1234", created_by="admin", db_path=db)
        entries = [e for e in crud.list_audit_logs(db_path=db) if e["action"] == "CREATE_CUSTOMER_LOGIN"]
        assert entries and "Temp1234" not in str(entries[0])

    @pytest.mark.parametrize(
        "customer, username, password, message",
        [
            ("NOPE", "someone", "Temp1234", "does not exist"),
            ("C001", "ab", "Temp1234", "at least 3"),
            ("C001", "has space", "Temp1234", "no spaces"),
            ("C001", "asha", "short1", "at least 8"),
        ],
    )
    def test_invalid_input_rejected(self, db, customer, username, password, message):
        with pytest.raises(CustomerLoginError, match=message):
            create_customer_login(customer, username, password, created_by="admin", db_path=db)
        assert crud.get_user_by_username(username, db_path=db) is None

    def test_one_login_per_customer(self, db):
        create_customer_login("C001", "asha", "Temp1234", created_by="admin", db_path=db)
        with pytest.raises(CustomerLoginError, match="already has a login"):
            create_customer_login("C001", "asha2", "Temp1234", created_by="admin", db_path=db)

    def test_username_must_be_unique_ignoring_case(self, db):
        create_customer_login("C001", "asha", "Temp1234", created_by="admin", db_path=db)
        with pytest.raises(CustomerLoginError, match="already taken"):
            create_customer_login("C002", "asha", "Temp1234", created_by="admin", db_path=db)
        with pytest.raises(CustomerLoginError, match="already taken"):
            create_customer_login("C002", "ASHA", "Temp1234", created_by="admin", db_path=db)

    def test_deactivated_customer_cannot_get_a_login(self, db):
        crud.deactivate_customer("C001", db_path=db)
        with pytest.raises(CustomerLoginError, match="deactivated"):
            create_customer_login("C001", "asha", "Temp1234", created_by="admin", db_path=db)

    def test_generated_temp_password_meets_the_policy(self):
        for _ in range(50):
            pwd = generate_temp_password()
            assert len(pwd) >= 8 and any(c.isalpha() for c in pwd) and any(c.isdigit() for c in pwd)


class TestCustomersScreen:
    @staticmethod
    def _admin(db):
        from src.database.seed import DEFAULT_ADMIN_USERNAME, ensure_default_admin

        ensure_default_admin(db_path=db)
        SessionManager.login(crud.get_user_by_username(DEFAULT_ADMIN_USERNAME, db_path=db), display_name="Admin")
        return SessionManager.current()

    def test_create_login_from_the_customers_personal_page(self, qtbot, db, monkeypatch):
        from PySide6.QtWidgets import QDialog, QMessageBox

        import ui.customers as cu

        page = cu.create_page(self._admin(db), db_path=db)
        qtbot.addWidget(page)
        page.open_customer("C001")
        profile = page.profile
        assert profile.login_button.isVisibleTo(profile) and "No login yet" in profile.login_label.text()

        monkeypatch.setattr(QMessageBox, "information", lambda *a, **k: None)

        def fake_exec(self):
            self.username_field.setText("asha")
            self.password_field.setText("Temp1234")
            self._save()
            return QDialog.Accepted if self.created_username else QDialog.Rejected

        monkeypatch.setattr(cu._CreateLoginDialog, "exec", fake_exec)
        profile.login_button.click()

        assert crud.get_user_for_customer("C001", db_path=db)["username"] == "asha"
        assert not profile.login_button.isVisibleTo(profile)          # one login per customer
        assert "asha" in profile.login_label.text()
        page.show_list()
        assert page.table.item(0, 7).text() == "asha"                  # list's Login column updated

    def test_dialog_shows_error_and_stays_open_on_duplicate(self, qtbot, db):
        import ui.customers as cu

        create_customer_login("C002", "taken", "Temp1234", created_by="admin", db_path=db)
        dlg = cu._CreateLoginDialog(crud.get_customer("C001", db_path=db), "admin", db_path=db)
        qtbot.addWidget(dlg)
        dlg.username_field.setText("taken")
        dlg._save()
        assert "already taken" in dlg.error_label.text() and dlg.created_username is None
        assert dlg.password_field.text()      # a suggested password was pre-filled


class TestEndToEndCustomerView:
    def test_new_customer_signs_in_and_sees_only_their_own_data(self, qtbot, db, monkeypatch):
        from ui import login_window as lw
        from ui.main_window import MainWindow
        from ui.transactions import create_page as transactions_page

        create_customer_login("C001", "asha", "Temp1234", created_by="admin", db_path=db)

        def fake_exec(self):                       # the forced "choose your own password" dialog
            self.new_password_field.setText("MyOwn#Pass9")
            self.confirm_password_field.setText("MyOwn#Pass9")
            self._submit()
            return self.result()

        monkeypatch.setattr(lw._ForcePasswordChangeDialog, "exec", fake_exec)
        win = lw.LoginWindow(db_path=db)
        qtbot.addWidget(win)
        win.username_field.setText("asha")
        win.password_field.setText("Temp1234")
        with qtbot.waitSignal(win.login_successful, timeout=5000):
            win._attempt_login()

        session = SessionManager.current()
        assert session.is_customer and session.customer_id == "C001"
        assert verify_password("MyOwn#Pass9", crud.get_user_by_username("asha", db_path=db)["password_hash"])
        assert not verify_password("Temp1234", crud.get_user_by_username("asha", db_path=db)["password_hash"])

        main = MainWindow(db_path=db)
        qtbot.addWidget(main)
        assert set(main._nav_buttons) == {"dashboard", "transactions", "fraud_alerts"}

        page = transactions_page(session, db_path=db)
        qtbot.addWidget(page)
        merchants = {page.table.item(r, 3).text() for r in range(page.table.rowCount()) if page.table.item(r, 3)}
        assert merchants == {"Mine1", "Mine2"}          # never "NotMine"
