"""
tests/test_customer_profile_ui.py

The admin's Customers screen: a clean list, and a personal page per customer
showing ONLY that customer's data (transactions one at a time, cards, cases).
"""

import json
import os
from datetime import date

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import pytest
from PySide6.QtWidgets import QMessageBox, QPushButton

import ui.customers as cu
from src.database import crud
from src.database.seed import DEFAULT_ADMIN_USERNAME, ensure_default_admin
from src.session.session_manager import SessionManager

pytestmark = pytest.mark.gui
TODAY = date.today().strftime("%Y-%m-%d")


@pytest.fixture(autouse=True)
def _clean_session():
    SessionManager.logout()
    yield
    SessionManager.logout()


@pytest.fixture
def db(temp_db):
    for cid, name in (("C001", "Asha Rai"), ("C002", "Bikash Thapa")):
        crud.create_customer(cid, name, email=f"{cid}@x.com", db_path=temp_db)
    crud.create_card("CARD1", "C001", "4242", "credit", db_path=temp_db)
    crud.create_card("CARD2", "C002", "9999", "debit", db_path=temp_db)
    for i in range(15):                                   # 15 > one page (12)
        crud.create_transaction(f"A{i:02d}", "C001", "CARD1", 100.0 + i, f"{TODAY} 10:{i:02d}:00",
                                merchant=f"Mine{i}", db_path=temp_db)
    crud.create_transaction("B00", "C002", "CARD2", 5000.0, f"{TODAY} 11:00:00", merchant="NotMine", db_path=temp_db)
    reasons = ["Amount is 9x higher than usual", "Unusual hour (3 AM)"]
    crud.create_fraud_prediction("A14", "random_forest", 1, 0.93, rule_score=0.93,
                                 reasons=json.dumps(reasons), risk_level="CRITICAL", db_path=temp_db)
    crud.create_fraud_case("A14", "C001", 0.93, "CRITICAL", db_path=temp_db)
    return temp_db


@pytest.fixture
def page(qtbot, db):
    ensure_default_admin(db_path=db)
    SessionManager.login(crud.get_user_by_username(DEFAULT_ADMIN_USERNAME, db_path=db), display_name="Admin")
    p = cu.create_page(SessionManager.current(), db_path=db)
    qtbot.addWidget(p)
    return p


def _col(table, col):
    return [table.item(r, col).text() for r in range(table.rowCount()) if table.item(r, col)]


class TestList:
    def test_one_open_button_per_row_and_no_crowded_actions(self, page):
        assert page.table.rowCount() == 2
        for row in range(2):
            buttons = page.table.cellWidget(row, 9).text()
            assert buttons == "Open ›"

    def test_empty_state_span_does_not_swallow_rows_later(self, page):
        """Regression: 'No customers found.' merges row 0 across every column; that merge
        must be cleared when rows come back (it used to hide the first customer)."""
        page.search_field.setText("zzzz-no-match")
        assert page.table.columnSpan(0, 0) == page.table.columnCount()
        page.search_field.setText("")
        assert page.table.columnSpan(0, 0) == 1
        assert _col(page.table, 0) == ["Asha Rai", "Bikash Thapa"]
        assert page.table.cellWidget(0, 9) is not None

    def test_double_click_and_open_button_open_the_personal_page(self, page):
        page.table.cellWidget(1, 9).click()
        assert page.stack.currentWidget() is page.profile and page.profile.customer_id == "C002"
        page.show_list()
        page.table.cellDoubleClicked.emit(0, 0)
        assert page.profile.customer_id == "C001"


class TestPersonalPage:
    def test_shows_only_this_customers_figures_and_transactions(self, page):
        page.open_customer("C001")
        p = page.profile
        assert p.name_label.text() == "Asha Rai"
        assert p.stat_txns.value_label.text() == "15" and p.stat_cards.value_label.text() == "1"
        assert p.stat_suspicious.value_label.text() == "1" and p.stat_cases.value_label.text() == "1"
        merchants = set(_col(p.txn_table, 2))
        assert merchants and all(m.startswith("Mine") for m in merchants) and "NotMine" not in merchants

    def test_pagination_reaches_the_remaining_transactions(self, page):
        page.open_customer("C001")
        p = page.profile
        assert p.txn_table.rowCount() == 12 and p.next_button.isEnabled() and not p.prev_button.isEnabled()
        p.next_button.click()
        assert p.txn_table.rowCount() == 3 and not p.next_button.isEnabled() and p.prev_button.isEnabled()

    def test_risk_filter(self, page):
        page.open_customer("C001")
        p = page.profile
        p.risk_filter.setCurrentIndex(p.risk_filter.findData("CRITICAL"))
        assert p.txn_table.rowCount() == 1 and _col(p.txn_table, 2) == ["Mine14"]
        p.risk_filter.setCurrentIndex(p.risk_filter.findData("LOW"))
        assert _col(p.txn_table, 0) == ["No transactions match this filter."]

    def test_selecting_a_transaction_explains_why_it_was_flagged(self, page):
        page.open_customer("C001")
        p = page.profile
        row = _col(p.txn_table, 2).index("Mine14")
        p.txn_table.selectRow(row)
        text = p.txn_detail.text()
        assert "A14" in text and "93/100" in text and "CRITICAL" in text
        assert "9x higher" in text and "Unusual hour" in text

    def test_unscored_transaction_says_so(self, page):
        page.open_customer("C001")
        p = page.profile
        p.txn_table.selectRow(_col(p.txn_table, 2).index("Mine13"))
        assert "not been scored" in p.txn_detail.text()

    def test_cards_and_cases_tabs(self, page):
        page.open_customer("C001")
        p = page.profile
        assert _col(p.cards_table, 0) == ["**** **** **** 4242"]
        assert _col(p.cases_table, 1) == ["A14"] and "93/100" in _col(p.cases_table, 3)
        page.open_customer("C002")
        assert _col(page.profile.cases_table, 0) == ["No fraud cases for this customer."]

    def test_back_returns_to_a_refreshed_list(self, page):
        page.open_customer("C001")
        page.profile.back_button.click()
        assert page.stack.currentIndex() == 0 and page.profile is None

    def test_deactivate_from_the_personal_page(self, page, monkeypatch):
        monkeypatch.setattr(QMessageBox, "question", lambda *a, **k: QMessageBox.Yes)
        page.open_customer("C002")
        p = page.profile
        p.deactivate_button.click()
        assert crud.get_customer("C002", db_path=page.db_path)["status"] != "active"
        assert not p.deactivate_button.isVisibleTo(p) and not p.login_button.isVisibleTo(p)
        assert "deactivated" in p.login_label.text()

    def test_login_status_reflects_must_change_password(self, page, db):
        from src.session.customer_accounts import create_customer_login

        create_customer_login("C001", "asha", "Temp1234", created_by="admin", db_path=db)
        page.open_customer("C001")
        assert "asha" in page.profile.login_label.text() and "first sign-in" in page.profile.login_label.text()
