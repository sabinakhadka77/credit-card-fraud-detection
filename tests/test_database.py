"""
tests/test_database.py

Section 38 requires: customer creation, card creation, transaction insertion,
fraud case creation — all against a temp DB (never the real one).
"""

import sqlite3

import pytest

from src.database import crud
from src.utils.security import hash_password, verify_password


pytestmark = pytest.mark.database


class TestUsers:
    def test_create_and_fetch_user(self, temp_db):
        crud.create_user(
            "admin1", hash_password("secret123"), "admin", db_path=temp_db
        )
        user = crud.get_user_by_username("admin1", db_path=temp_db)
        assert user is not None
        assert user["role"] == "admin"
        assert verify_password("secret123", user["password_hash"])
        assert not verify_password("wrong-password", user["password_hash"])

    def test_password_is_never_stored_in_plaintext(self, temp_db):
        crud.create_user(
            "admin2", hash_password("hunter2"), "admin", db_path=temp_db
        )
        user = crud.get_user_by_username("admin2", db_path=temp_db)
        assert "hunter2" not in user["password_hash"]

    def test_duplicate_username_rejected(self, temp_db):
        crud.create_user("dupe", hash_password("a"), "admin", db_path=temp_db)
        with pytest.raises(sqlite3.IntegrityError):
            crud.create_user("dupe", hash_password("b"), "admin", db_path=temp_db)


class TestCustomers:
    def test_create_customer(self, temp_db):
        crud.create_customer(
            "CUST001", "Ram Sharma", email="ram@example.com",
            account_number_masked="****1234", db_path=temp_db,
        )
        customer = crud.get_customer("CUST001", db_path=temp_db)
        assert customer["full_name"] == "Ram Sharma"
        assert customer["status"] == "active"

    def test_update_and_deactivate_customer(self, temp_db):
        crud.create_customer("CUST002", "Sita Thapa", db_path=temp_db)
        crud.update_customer("CUST002", db_path=temp_db, phone="9800000000")
        assert crud.get_customer("CUST002", db_path=temp_db)["phone"] == "9800000000"

        crud.deactivate_customer("CUST002", db_path=temp_db)
        assert crud.get_customer("CUST002", db_path=temp_db)["status"] == "inactive"

    def test_search_customers(self, temp_db):
        crud.create_customer("CUST003", "Hari KC", email="hari@example.com", db_path=temp_db)
        results = crud.search_customers("Hari", db_path=temp_db)
        assert any(c["customer_id"] == "CUST003" for c in results)


class TestCards:
    def test_create_card_requires_existing_customer(self, temp_db):
        with pytest.raises(sqlite3.IntegrityError):
            crud.create_card("CARDX", "NO_SUCH_CUSTOMER", "0000", "Visa", db_path=temp_db)

    def test_create_card_success(self, temp_db):
        crud.create_customer("CUST004", "Anita Rai", db_path=temp_db)
        crud.create_card("CARD004", "CUST004", "4521", "Visa", db_path=temp_db)
        cards = crud.list_cards_for_customer("CUST004", db_path=temp_db)
        assert len(cards) == 1
        assert cards[0]["last_four_digits"] == "4521"

    def test_list_all_cards_enriched_with_customer_name(self, temp_db):
        crud.create_customer("CUST005", "Bikash Gurung", db_path=temp_db)
        crud.create_customer("CUST006", "Sita Thapa", db_path=temp_db)
        crud.create_card("CARD005", "CUST005", "1111", "Visa Debit", db_path=temp_db)
        crud.create_card("CARD006", "CUST006", "2222", "Mastercard Credit", db_path=temp_db)

        all_cards = crud.list_all_cards(db_path=temp_db)
        assert len(all_cards) == 2
        names = {c["customer_name"] for c in all_cards}
        assert names == {"Bikash Gurung", "Sita Thapa"}  # never a bare customer_id (Section 7)

    def test_list_all_cards_filters_by_status(self, temp_db):
        crud.create_customer("CUST007", "Ram Sharma", db_path=temp_db)
        crud.create_card("CARD007", "CUST007", "3333", "Visa", db_path=temp_db)
        crud.create_card("CARD008", "CUST007", "4444", "Visa", db_path=temp_db)
        crud.update_card_status("CARD008", "blocked", db_path=temp_db)

        active = crud.list_all_cards(status="active", db_path=temp_db)
        blocked = crud.list_all_cards(status="blocked", db_path=temp_db)
        assert [c["card_id"] for c in active] == ["CARD007"]
        assert [c["card_id"] for c in blocked] == ["CARD008"]

    def test_update_card_status_roundtrip(self, temp_db):
        crud.create_customer("CUST008", "Hari KC", db_path=temp_db)
        crud.create_card("CARD009", "CUST008", "5555", "Visa", db_path=temp_db)

        updated = crud.update_card_status("CARD009", "blocked", db_path=temp_db)
        assert updated is True
        card = crud.list_cards_for_customer("CUST008", db_path=temp_db)[0]
        assert card["status"] == "blocked"

    def test_update_card_status_unknown_card_returns_false(self, temp_db):
        assert crud.update_card_status("NO_SUCH_CARD", "blocked", db_path=temp_db) is False


class TestTransactions:
    def _make_customer_and_card(self, temp_db, cust_id="CUST010", card_id="CARD010"):
        crud.create_customer(cust_id, "Bikash Gurung", db_path=temp_db)
        crud.create_card(card_id, cust_id, "9999", "Mastercard", db_path=temp_db)
        return cust_id, card_id

    def test_insert_transaction(self, temp_db):
        cust_id, card_id = self._make_customer_and_card(temp_db)
        crud.create_transaction(
            "TXN010", cust_id, card_id, 185000.0, "2026-08-09T10:30:10",
            merchant="Electronics Store", location="Pokhara", db_path=temp_db,
        )
        txn = crud.get_transaction("TXN010", db_path=temp_db)
        assert txn["amount"] == 185000.0
        assert txn["customer_id"] == cust_id

    def test_transaction_requires_existing_customer_and_card(self, temp_db):
        with pytest.raises(sqlite3.IntegrityError):
            crud.create_transaction(
                "TXNBAD", "GHOST_CUST", "GHOST_CARD", 100.0, "2026-08-09T10:00:00",
                db_path=temp_db,
            )

    def test_list_transactions_filters_by_customer_and_amount(self, temp_db):
        cust_id, card_id = self._make_customer_and_card(temp_db, "CUST011", "CARD011")
        crud.create_transaction("TXN011A", cust_id, card_id, 500.0, "2026-08-09T09:00:00", db_path=temp_db)
        crud.create_transaction("TXN011B", cust_id, card_id, 90000.0, "2026-08-09T09:05:00", db_path=temp_db)

        high_value = crud.list_transactions(customer_id=cust_id, min_amount=10000, db_path=temp_db)
        assert len(high_value) == 1
        assert high_value[0]["transaction_id"] == "TXN011B"

    def test_list_transactions_filters_by_date_range(self, temp_db):
        cust_id, card_id = self._make_customer_and_card(temp_db, "CUST012", "CARD012")
        crud.create_transaction("TXN012A", cust_id, card_id, 100.0, "2026-08-01 09:00:00", db_path=temp_db)
        crud.create_transaction("TXN012B", cust_id, card_id, 200.0, "2026-08-15 09:00:00", db_path=temp_db)
        crud.create_transaction("TXN012C", cust_id, card_id, 300.0, "2026-08-30 09:00:00", db_path=temp_db)

        in_range = crud.list_transactions(
            customer_id=cust_id, date_from="2026-08-05 00:00:00", date_to="2026-08-20 23:59:59",
            db_path=temp_db,
        )
        assert [t["transaction_id"] for t in in_range] == ["TXN012B"]

    def test_list_transactions_filters_by_risk_level_and_status(self, temp_db):
        cust_id, card_id = self._make_customer_and_card(temp_db, "CUST013", "CARD013")
        crud.create_transaction(
            "TXN013A", cust_id, card_id, 500.0, "2026-08-09T09:00:00",
            status="APPROVED", db_path=temp_db,
        )
        crud.create_transaction(
            "TXN013B", cust_id, card_id, 185000.0, "2026-08-09T09:05:00",
            status="ALERT", db_path=temp_db,
        )
        crud.create_fraud_prediction("TXN013A", "random_forest", 0, 0.05, "LOW", db_path=temp_db)
        crud.create_fraud_prediction("TXN013B", "random_forest", 1, 0.95, "CRITICAL", db_path=temp_db)

        critical = crud.list_transactions(customer_id=cust_id, risk_level="CRITICAL", db_path=temp_db)
        assert [t["transaction_id"] for t in critical] == ["TXN013B"]

        alerts = crud.list_transactions(customer_id=cust_id, status="ALERT", db_path=temp_db)
        assert [t["transaction_id"] for t in alerts] == ["TXN013B"]

    def test_list_transactions_pagination(self, temp_db):
        cust_id, card_id = self._make_customer_and_card(temp_db, "CUST014", "CARD014")
        for i in range(5):
            crud.create_transaction(
                f"TXN014{i}", cust_id, card_id, 100.0 + i, f"2026-08-{9 + i:02d} 09:00:00", db_path=temp_db,
            )

        page1 = crud.list_transactions(customer_id=cust_id, limit=2, offset=0, db_path=temp_db)
        page2 = crud.list_transactions(customer_id=cust_id, limit=2, offset=2, db_path=temp_db)
        assert len(page1) == 2
        assert len(page2) == 2
        assert {t["transaction_id"] for t in page1}.isdisjoint({t["transaction_id"] for t in page2})

    def test_count_transactions(self, temp_db):
        cust_id, card_id = self._make_customer_and_card(temp_db, "CUST015", "CARD015")
        assert crud.count_transactions(db_path=temp_db) == 0
        crud.create_transaction("TXN015A", cust_id, card_id, 100.0, "2026-08-09T09:00:00", db_path=temp_db)
        crud.create_transaction("TXN015B", cust_id, card_id, 200.0, "2026-08-09T09:05:00", db_path=temp_db)
        assert crud.count_transactions(db_path=temp_db) == 2


class TestFraudPredictionsAndCases:
    def _setup_transaction(self, temp_db):
        crud.create_customer("CUST020", "Ram Sharma", db_path=temp_db)
        crud.create_card("CARD020", "CUST020", "4521", "Visa", db_path=temp_db)
        crud.create_transaction(
            "TXN020", "CUST020", "CARD020", 185000.0, "2026-08-09T10:30:10", db_path=temp_db
        )
        return "TXN020", "CUST020"

    def test_prediction_and_case_creation(self, temp_db):
        txn_id, cust_id = self._setup_transaction(temp_db)
        crud.create_fraud_prediction(txn_id, "random_forest", 1, 0.968, "CRITICAL", db_path=temp_db)
        pred = crud.get_latest_prediction_for_transaction(txn_id, db_path=temp_db)
        assert pred["risk_level"] == "CRITICAL"

        case_id = crud.create_fraud_case(txn_id, cust_id, 0.968, "CRITICAL", db_path=temp_db)
        case = crud.get_fraud_case(case_id, db_path=temp_db)
        assert case["status"] == "Pending"

    def test_case_notes_audit_trail(self, temp_db):
        txn_id, cust_id = self._setup_transaction(temp_db)
        case_id = crud.create_fraud_case(txn_id, cust_id, 0.9, "HIGH", db_path=temp_db)

        crud.add_fraud_case_note(case_id, "officer1", "Contacted customer.", db_path=temp_db)
        crud.add_fraud_case_note(case_id, "officer1", "Customer confirmed fraud.", db_path=temp_db)

        notes = crud.list_notes_for_case(case_id, db_path=temp_db)
        assert len(notes) == 2
        assert notes[0]["note_text"] == "Contacted customer."
        assert all(n["investigator_username"] == "officer1" for n in notes)

    def test_case_status_transition(self, temp_db):
        txn_id, cust_id = self._setup_transaction(temp_db)
        case_id = crud.create_fraud_case(txn_id, cust_id, 0.95, "CRITICAL", db_path=temp_db)

        crud.update_fraud_case_status(case_id, "Under Review", db_path=temp_db)
        assert crud.get_fraud_case(case_id, db_path=temp_db)["status"] == "Under Review"

        crud.update_fraud_case_status(case_id, "Confirmed Fraud", investigator_notes="Verified.", db_path=temp_db)
        case = crud.get_fraud_case(case_id, db_path=temp_db)
        assert case["status"] == "Confirmed Fraud"
        assert case["investigator_notes"] == "Verified."


class TestAppSettings:
    def test_default_settings_seeded(self, temp_db):
        settings = crud.get_all_settings(db_path=temp_db)
        assert "active_model" in settings
        assert "risk_threshold_low_max" in settings

    def test_set_and_get_setting_roundtrip(self, temp_db):
        crud.set_setting("active_model", "decision_tree", db_path=temp_db)
        assert crud.get_setting("active_model", db_path=temp_db) == "decision_tree"

    def test_get_setting_missing_key_returns_default(self, temp_db):
        assert crud.get_setting("does_not_exist", default="fallback", db_path=temp_db) == "fallback"


class TestModelTrainingRuns:
    def test_record_and_get_best_by_f1(self, temp_db):
        crud.record_training_run(
            "logistic_regression", "creditcard.csv", 0.97, 0.70, 0.60, 0.646,
            0.90, 0.65, 3.1, "models/logistic_regression.pkl", db_path=temp_db,
        )
        crud.record_training_run(
            "random_forest", "creditcard.csv", 0.999, 0.93, 0.88, 0.905,
            0.98, 0.91, 12.4, "models/random_forest.pkl", db_path=temp_db,
        )
        best = crud.get_best_model_by_f1(db_path=temp_db)
        assert best["model_name"] == "random_forest"
