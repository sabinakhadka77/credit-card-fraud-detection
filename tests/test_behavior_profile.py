"""
tests/test_behavior_profile.py

Section 26A: customer behavioral profiling. Covers:
  * insufficient history -> profile flags itself unreliable, no anomaly checks fire
  * a clean, established profile -> no false-positive flags on a normal transaction
  * amount / merchant / time / device / new-location anomalies each fire independently
  * impossible-travel (location changed too fast) detection
"""

from __future__ import annotations

import pandas as pd
import pytest

from config.settings import MIN_HISTORY_FOR_PROFILE
from src.database import crud
from src.detection.behavior_profile import (
    build_customer_profile,
    evaluate_transaction_against_profile,
    evaluate_travel_pattern,
)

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


def _seed_history(temp_db, customer_id, card_id, n=10, amount=1000.0, hour=12,
                   category="Grocery", location="Kathmandu", device="Mobile App"):
    for i in range(n):
        crud.create_transaction(
            transaction_id=f"TXN{i:04d}",
            customer_id=customer_id, card_id=card_id, amount=amount,
            transaction_time=f"2026-01-{i + 1:02d} {hour:02d}:00:00",
            merchant="Local Shop", merchant_category=category, location=location,
            transaction_type="POS", device=device, status="APPROVED", db_path=temp_db,
        )


class TestInsufficientHistory:
    def test_profile_marks_itself_unreliable_below_minimum(self, temp_db, customer):
        customer_id, card_id = customer
        _seed_history(temp_db, customer_id, card_id, n=MIN_HISTORY_FOR_PROFILE - 1)
        profile = build_customer_profile(customer_id, db_path=temp_db)
        assert profile.has_sufficient_history is False

    def test_no_anomaly_flags_with_insufficient_history(self, temp_db, customer):
        customer_id, card_id = customer
        _seed_history(temp_db, customer_id, card_id, n=2, amount=500.0)
        profile = build_customer_profile(customer_id, db_path=temp_db)
        flags = evaluate_transaction_against_profile(
            profile, amount=500000.0, transaction_time="2026-02-01 03:00:00",
            merchant_category="Electronics", location="London", device="Unknown Device",
        )
        assert flags == []


class TestEstablishedProfile:
    def test_normal_transaction_raises_no_flags(self, temp_db, customer):
        customer_id, card_id = customer
        _seed_history(temp_db, customer_id, card_id, n=10, amount=1000.0, hour=12)
        profile = build_customer_profile(customer_id, db_path=temp_db)
        assert profile.has_sufficient_history is True
        flags = evaluate_transaction_against_profile(
            profile, amount=1100.0, transaction_time="2026-02-01 12:00:00",
            merchant_category="Grocery", location="Kathmandu", device="Mobile App",
        )
        assert flags == []

    def test_amount_anomaly_flagged(self, temp_db, customer):
        customer_id, card_id = customer
        _seed_history(temp_db, customer_id, card_id, n=10, amount=1000.0)
        profile = build_customer_profile(customer_id, db_path=temp_db)
        flags = evaluate_transaction_against_profile(
            profile, amount=50000.0, transaction_time="2026-02-01 12:00:00",
            merchant_category="Grocery", location="Kathmandu", device="Mobile App",
        )
        assert any(f[0] == "amount" for f in flags)

    def test_unusual_merchant_category_flagged(self, temp_db, customer):
        customer_id, card_id = customer
        _seed_history(temp_db, customer_id, card_id, n=10, category="Grocery")
        profile = build_customer_profile(customer_id, db_path=temp_db)
        flags = evaluate_transaction_against_profile(
            profile, amount=1000.0, transaction_time="2026-02-01 12:00:00",
            merchant_category="Electronics", location="Kathmandu", device="Mobile App",
        )
        assert any(f[0] == "merchant" for f in flags)

    def test_unusual_hour_flagged(self, temp_db, customer):
        customer_id, card_id = customer
        _seed_history(temp_db, customer_id, card_id, n=10, hour=12)
        profile = build_customer_profile(customer_id, db_path=temp_db)
        flags = evaluate_transaction_against_profile(
            profile, amount=1000.0, transaction_time="2026-02-01 03:00:00",
            merchant_category="Grocery", location="Kathmandu", device="Mobile App",
        )
        assert any(f[0] == "time" for f in flags)

    def test_new_device_flagged(self, temp_db, customer):
        customer_id, card_id = customer
        _seed_history(temp_db, customer_id, card_id, n=10, device="Mobile App")
        profile = build_customer_profile(customer_id, db_path=temp_db)
        flags = evaluate_transaction_against_profile(
            profile, amount=1000.0, transaction_time="2026-02-01 12:00:00",
            merchant_category="Grocery", location="Kathmandu", device="Unknown Laptop",
        )
        assert any(f[0] == "device" for f in flags)

    def test_new_location_flagged(self, temp_db, customer):
        customer_id, card_id = customer
        _seed_history(temp_db, customer_id, card_id, n=10, location="Kathmandu")
        profile = build_customer_profile(customer_id, db_path=temp_db)
        flags = evaluate_transaction_against_profile(
            profile, amount=1000.0, transaction_time="2026-02-01 12:00:00",
            merchant_category="Grocery", location="London", device="Mobile App",
        )
        assert any(f[0] == "location" for f in flags)

    def test_summary_lines_are_readable(self, temp_db, customer):
        customer_id, card_id = customer
        _seed_history(temp_db, customer_id, card_id, n=10)
        profile = build_customer_profile(customer_id, db_path=temp_db)
        lines = profile.summary_lines()
        assert any("Average transaction" in l for l in lines)
        assert any("Known devices" in l for l in lines)


class TestImpossibleTravel:
    def test_fast_location_change_flagged(self, temp_db, customer):
        customer_id, card_id = customer
        crud.create_transaction(
            transaction_id="TXN0001", customer_id=customer_id, card_id=card_id,
            amount=1000.0, transaction_time="2026-02-01 12:00:00", merchant="Shop",
            merchant_category="Grocery", location="Kathmandu", transaction_type="POS",
            device="Mobile App", status="APPROVED", db_path=temp_db,
        )
        flag = evaluate_travel_pattern(customer_id, "London", "2026-02-01 12:10:00", db_path=temp_db)
        assert flag is not None
        assert flag[0] == "location"

    def test_slow_location_change_not_flagged_as_impossible_travel(self, temp_db, customer):
        customer_id, card_id = customer
        crud.create_transaction(
            transaction_id="TXN0001", customer_id=customer_id, card_id=card_id,
            amount=1000.0, transaction_time="2026-02-01 12:00:00", merchant="Shop",
            merchant_category="Grocery", location="Kathmandu", transaction_type="POS",
            device="Mobile App", status="APPROVED", db_path=temp_db,
        )
        flag = evaluate_travel_pattern(customer_id, "London", "2026-02-02 12:00:00", db_path=temp_db)
        assert flag is None

    def test_no_prior_transaction_returns_none(self, temp_db, customer):
        customer_id, _ = customer
        flag = evaluate_travel_pattern(customer_id, "London", "2026-02-01 12:00:00", db_path=temp_db)
        assert flag is None
