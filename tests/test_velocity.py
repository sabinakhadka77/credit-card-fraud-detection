"""
tests/test_velocity.py

Doc item 4: transaction velocity detection — a simple time-window rule
(not another ML model). Covers short-window and long-window bursts, and
confirms a normally-paced customer is never flagged.
"""

from __future__ import annotations

import pytest

from config.settings import (
    VELOCITY_LONG_WINDOW_THRESHOLD_COUNT,
    VELOCITY_SHORT_WINDOW_THRESHOLD_COUNT,
)
from src.database import crud
from src.detection.velocity import check_velocity, velocity_reason

pytestmark = pytest.mark.detection


@pytest.fixture
def customer(temp_db):
    crud.create_customer(
        "CUST001", "Ram Sharma", email="ram@example.com", phone="9800000001",
        address="Kathmandu", account_number_masked="****1234", db_path=temp_db,
    )
    crud.create_card(
        "CARD001", "CUST001", last_four_digits="4521", card_type="Visa Debit",
        issue_date="2024-01-01", expiry_date="2029-01-01", db_path=temp_db,
    )
    return "CUST001", "CARD001"


def _txn(temp_db, txn_id, customer_id, card_id, minute, amount=500.0):
    crud.create_transaction(
        transaction_id=txn_id, customer_id=customer_id, card_id=card_id, amount=amount,
        transaction_time=f"2026-02-01 20:{minute:02d}:00", merchant="Shop",
        merchant_category="Grocery", location="Kathmandu", transaction_type="POS",
        device="Mobile App", status="APPROVED", db_path=temp_db,
    )


class TestVelocityDetection:
    def test_normal_pace_is_not_high_velocity(self, temp_db, customer):
        customer_id, card_id = customer
        _txn(temp_db, "TXN0001", customer_id, card_id, minute=0)
        result = check_velocity(customer_id, as_of="2026-02-01 20:30:00", db_path=temp_db)
        assert result.is_high_velocity is False
        assert velocity_reason(result) is None

    def test_short_window_burst_is_flagged(self, temp_db, customer):
        customer_id, card_id = customer
        for i in range(VELOCITY_SHORT_WINDOW_THRESHOLD_COUNT):
            _txn(temp_db, f"TXN{i:04d}", customer_id, card_id, minute=i)
        result = check_velocity(
            customer_id, as_of="2026-02-01 20:04:30", db_path=temp_db
        )
        assert result.transactions_last_short_window >= VELOCITY_SHORT_WINDOW_THRESHOLD_COUNT
        assert result.is_high_velocity is True
        assert velocity_reason(result) is not None

    def test_long_window_burst_is_flagged(self, temp_db, customer):
        customer_id, card_id = customer
        # Spread across the hour but outside the short window, so only the
        # long-window count trips.
        for i in range(VELOCITY_LONG_WINDOW_THRESHOLD_COUNT):
            crud.create_transaction(
                transaction_id=f"TXN{i:04d}", customer_id=customer_id, card_id=card_id,
                amount=500.0, transaction_time=f"2026-02-01 20:{(i * 8) % 50:02d}:00",
                merchant="Shop", merchant_category="Grocery", location="Kathmandu",
                transaction_type="POS", device="Mobile App", status="APPROVED", db_path=temp_db,
            )
        result = check_velocity(customer_id, as_of="2026-02-01 20:59:00", db_path=temp_db)
        assert result.transactions_last_long_window >= VELOCITY_LONG_WINDOW_THRESHOLD_COUNT
        assert result.is_high_velocity is True

    def test_transactions_outside_long_window_are_excluded(self, temp_db, customer):
        customer_id, card_id = customer
        _txn(temp_db, "TXN0001", customer_id, card_id, minute=0)  # 20:00
        result = check_velocity(customer_id, as_of="2026-02-01 22:00:00", db_path=temp_db)
        assert result.transactions_last_long_window == 0
        assert result.transactions_last_short_window == 0
