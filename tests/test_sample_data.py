"""
tests/test_sample_data.py

Covers Section 12/39/40: demo data generator produces the right shape and
count, the CSV validates cleanly, --reset avoids unique-constraint failures,
and validate_demo_transactions() correctly flags bad rows (never silently
discarding them).
"""

import random
import sqlite3

import pandas as pd
import pytest

from scripts.generate_demo_data import (
    DEFAULT_DIFFICULTY,
    DIFFICULTY_LEVELS,
    generate_cards,
    generate_customers,
    generate_transactions,
    reset_generated_data,
    run,
)
from src.database import crud
from src.preprocessing.cleaning import validate_demo_transactions

pytestmark = pytest.mark.database


class TestGenerateDemoData:
    def test_generates_expected_counts(self, temp_db, tmp_path):
        out_csv = tmp_path / "demo_transactions.csv"
        result = run(
            n_customers=20, n_transactions=300, fraud_ratio=0.10,
            seed=1, db_path=temp_db, out_path=out_csv,
        )
        assert result["customers"] == 20
        assert result["transactions"] == 300
        assert result["fraud_count"] + result["legitimate_count"] == 300
        assert result["fraud_count"] > 0  # both classes present (Section 13)
        assert result["legitimate_count"] > 0

    def test_customers_within_required_range(self, temp_db, tmp_path):
        with pytest.raises(ValueError):
            run(n_customers=5, n_transactions=100, db_path=temp_db, out_path=tmp_path / "x.csv")
        with pytest.raises(ValueError):
            run(n_customers=100, n_transactions=100, db_path=temp_db, out_path=tmp_path / "x.csv")

    def test_customers_and_cards_persisted_to_db(self, temp_db, tmp_path):
        run(n_customers=20, n_transactions=200, seed=2, db_path=temp_db, out_path=tmp_path / "demo.csv")
        customers = crud.list_customers(db_path=temp_db)
        assert len(customers) == 20
        # every customer has at least one card
        for c in customers:
            cards = crud.list_cards_for_customer(c["customer_id"], db_path=temp_db)
            assert 1 <= len(cards) <= 3

    def test_csv_validates_with_zero_invalid_rows(self, temp_db, tmp_path):
        out_csv = tmp_path / "demo_transactions.csv"
        result = run(n_customers=25, n_transactions=500, seed=3, db_path=temp_db, out_path=out_csv)
        v = result["validation"]
        assert v.total_records == 500
        assert v.invalid_count == 0
        assert v.duplicate_count == 0

    def test_rerun_without_reset_raises_unique_constraint(self, temp_db, tmp_path):
        out_csv = tmp_path / "demo.csv"
        run(n_customers=20, n_transactions=100, seed=4, db_path=temp_db, out_path=out_csv)
        with pytest.raises(sqlite3.IntegrityError):
            run(n_customers=20, n_transactions=100, seed=4, db_path=temp_db, out_path=out_csv)

    def test_rerun_with_reset_succeeds(self, temp_db, tmp_path):
        out_csv = tmp_path / "demo.csv"
        run(n_customers=20, n_transactions=100, seed=5, db_path=temp_db, out_path=out_csv)
        result = run(n_customers=22, n_transactions=150, seed=6, reset=True, db_path=temp_db, out_path=out_csv)
        assert result["customers"] == 22
        assert crud.count_transactions(db_path=temp_db) == 0  # generator never writes to `transactions` itself
        assert len(crud.list_customers(db_path=temp_db)) == 22

    def test_reset_cascades_dependent_rows(self, temp_db, tmp_path):
        run(n_customers=20, n_transactions=50, seed=7, db_path=temp_db, out_path=tmp_path / "demo.csv")
        customers = crud.list_customers(db_path=temp_db)
        first_customer = customers[0]["customer_id"]
        first_card = crud.list_cards_for_customer(first_customer, db_path=temp_db)[0]["card_id"]

        crud.create_transaction(
            "TXN_MANUAL", first_customer, first_card, 500.0, "2026-01-01T00:00:00", db_path=temp_db
        )
        assert crud.get_transaction("TXN_MANUAL", db_path=temp_db) is not None

        reset_generated_data(db_path=temp_db)
        assert crud.list_customers(db_path=temp_db) == []
        assert crud.get_transaction("TXN_MANUAL", db_path=temp_db) is None  # cascaded away


class TestValidateDemoTransactions:
    def test_flags_missing_required_column(self, tmp_path):
        csv_path = tmp_path / "bad.csv"
        pd.DataFrame([{"transaction_id": "TXN1", "amount": 100}]).to_csv(csv_path, index=False)
        result = validate_demo_transactions(csv_path)
        assert result.missing_columns  # required columns absent -> flagged, not crashed

    def test_flags_invalid_amount_and_duplicate_id(self, tmp_path):
        csv_path = tmp_path / "mixed.csv"
        rows = [
            {
                "transaction_id": "TXN1", "customer_id": "CUST1", "customer_name": "A",
                "card_last4": "1234", "amount": -50, "transaction_time": "2026-01-01 10:00:00",
                "merchant": "M", "merchant_category": "Grocery", "location": "Kathmandu",
                "transaction_type": "POS", "device": "POS Terminal", "is_fraud": 0,
            },
            {
                "transaction_id": "TXN1", "customer_id": "CUST1", "customer_name": "A",
                "card_last4": "1234", "amount": 500, "transaction_time": "2026-01-01 10:05:00",
                "merchant": "M", "merchant_category": "Grocery", "location": "Kathmandu",
                "transaction_type": "POS", "device": "POS Terminal", "is_fraud": 0,
            },
        ]
        pd.DataFrame(rows).to_csv(csv_path, index=False)
        result = validate_demo_transactions(csv_path)
        assert result.total_records == 2
        assert result.invalid_count >= 1  # negative amount row is invalid
        assert result.duplicate_count == 1  # second TXN1 is a duplicate id

    def test_does_not_silently_discard_invalid_rows(self, tmp_path):
        csv_path = tmp_path / "bad_amount.csv"
        rows = [{
            "transaction_id": "TXN9", "customer_id": "CUST9", "customer_name": "Z",
            "card_last4": "9999", "amount": "not_a_number", "transaction_time": "2026-01-01 10:00:00",
            "merchant": "M", "merchant_category": "Grocery", "location": "Kathmandu",
            "transaction_type": "POS", "device": "POS Terminal", "is_fraud": 0,
        }]
        pd.DataFrame(rows).to_csv(csv_path, index=False)
        result = validate_demo_transactions(csv_path)
        assert result.invalid_count == 1
        assert result.invalid_rows[0]["transaction_id"] == "TXN9"
        assert "invalid amount" in result.invalid_rows[0]["reasons"]


class TestDifficultyLevels:
    """The generator must be able to produce data where fraud and legitimate
    behaviour OVERLAP — otherwise every model scores ~100% and a model
    comparison proves nothing."""

    @staticmethod
    def _rows(difficulty, n=3000, seed=11):
        rng = random.Random(seed)
        customers = generate_customers(30, rng)
        cards = generate_cards(customers, rng)
        return generate_transactions(customers, cards, n, 0.10, rng, difficulty=difficulty)

    def test_default_is_realistic_and_levels_are_listed(self):
        assert DEFAULT_DIFFICULTY == "realistic"
        assert set(DIFFICULTY_LEVELS) == {"easy", "realistic", "hard"}

    def test_unknown_difficulty_is_rejected(self, temp_db, tmp_path):
        with pytest.raises(ValueError):
            run(n_customers=20, n_transactions=100, difficulty="impossible", db_path=temp_db, out_path=tmp_path / "x.csv")

    def test_realistic_contains_all_four_fraud_typologies(self):
        kinds = {r["fraud_type"] for r in self._rows("realistic") if r["is_fraud"]}
        assert kinds == {"takeover", "card_testing", "moderate", "stealth"}

    def test_easy_keeps_the_original_single_pattern(self):
        rows = self._rows("easy")
        assert {r["fraud_type"] for r in rows if r["is_fraud"]} == {"takeover"}
        # legitimate rows in easy mode never use the risky transaction types
        assert not {r["transaction_type"] for r in rows if not r["is_fraud"]} & {"International", "ATM Withdrawal"}

    def test_realistic_has_unusual_but_innocent_legitimate_rows(self):
        legit_types = {r["transaction_type"] for r in self._rows("realistic") if not r["is_fraud"]}
        assert {"International", "ATM Withdrawal"} <= legit_types

    def test_realistic_stealth_fraud_has_normal_amounts(self):
        """Stealth fraud must NOT be a big-amount outlier — that is the whole point."""
        rng = random.Random(3)
        customers = generate_customers(20, rng)
        by_id = {c["customer_id"]: c for c in customers}
        cards = generate_cards(customers, rng)
        rows = generate_transactions(customers, cards, 4000, 0.15, rng, difficulty="realistic")
        stealth = [r for r in rows if r["fraud_type"] == "stealth"]
        assert len(stealth) > 50
        ratios = [r["amount"] / by_id[r["customer_id"]]["_avg_amount"] for r in stealth]
        assert max(ratios) <= 1.9  # never far above the customer's usual amount

    def test_same_seed_gives_same_non_time_fields(self):
        strip = lambda rows: [{k: v for k, v in r.items() if k != "transaction_time"} for r in rows]  # noqa: E731
        assert strip(self._rows("realistic", n=300, seed=5)) == strip(self._rows("realistic", n=300, seed=5))

    def test_fraud_type_is_not_written_to_the_csv_by_default(self, temp_db, tmp_path):
        out = tmp_path / "d.csv"
        run(n_customers=20, n_transactions=200, seed=8, db_path=temp_db, out_path=out)
        assert "fraud_type" not in pd.read_csv(out).columns

    def test_fraud_type_can_be_requested_for_analysis(self, temp_db, tmp_path):
        out = tmp_path / "d.csv"
        run(n_customers=20, n_transactions=200, seed=8, db_path=temp_db, out_path=out, include_fraud_type=True)
        assert "fraud_type" in pd.read_csv(out).columns
