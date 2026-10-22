"""
tests/test_network_risk.py

Doc item 3: simple, local network/IP risk signals (no external API).
"""

from __future__ import annotations

import pytest

from src.database import crud
from src.detection.network_risk import check_network_risk

pytestmark = pytest.mark.detection


@pytest.fixture
def customer(temp_db):
    crud.create_customer("CUST001", "Ram Sharma", db_path=temp_db)
    crud.create_card("CARD001", "CUST001", "4521", "Visa Debit", db_path=temp_db)
    return "CUST001"


def _seed_history(temp_db, customer_id, n=10, ip="10.0.0.5", country="Nepal", network_type="Home Network"):
    for i in range(n):
        crud.create_transaction(
            transaction_id=f"TXN{i:04d}", customer_id=customer_id, card_id="CARD001",
            amount=1000, transaction_time=f"2026-02-{i + 1:02d} 12:00:00", merchant="Shop",
            merchant_category="Grocery", location="Kathmandu", transaction_type="POS",
            device="Mobile App", ip_address=ip, country=country, network_type=network_type,
            status="APPROVED", db_path=temp_db,
        )


class TestBlockedIp:
    def test_blocked_ip_is_critical_regardless_of_history(self, temp_db, customer):
        flag = check_network_risk(
            customer, "198.51.100.42", "Nepal", "Home Network",
            before_time="2026-02-20 12:00:00", db_path=temp_db,
        )
        assert flag is not None
        assert flag.severity == "Critical"
        assert flag.flag_type == "network"

    def test_blocked_ip_flagged_even_with_no_history(self, temp_db, customer):
        flag = check_network_risk(
            customer, "203.0.113.7", None, None,
            before_time="2026-02-20 12:00:00", db_path=temp_db,
        )
        assert flag is not None
        assert flag.severity == "Critical"


class TestHighRiskNetworkType:
    def test_vpn_flagged_high(self, temp_db, customer):
        flag = check_network_risk(
            customer, "51.2.3.4", "Nepal", "VPN",
            before_time="2026-02-20 12:00:00", db_path=temp_db,
        )
        assert flag is not None
        assert flag.severity == "High"

    def test_public_wifi_flagged_high(self, temp_db, customer):
        flag = check_network_risk(
            customer, "51.2.3.4", "Nepal", "Public WiFi",
            before_time="2026-02-20 12:00:00", db_path=temp_db,
        )
        assert flag is not None
        assert flag.severity == "High"

    def test_home_network_not_flagged_for_high_risk_type(self, temp_db, customer):
        _seed_history(temp_db, customer, n=10, ip="10.0.0.5", country="Nepal")
        flag = check_network_risk(
            customer, "10.0.0.5", "Nepal", "Home Network",
            before_time="2026-02-20 12:00:00", db_path=temp_db,
        )
        assert flag is None


class TestNewIpOrCountry:
    def test_new_ip_flagged_medium_with_sufficient_history(self, temp_db, customer):
        _seed_history(temp_db, customer, n=10, ip="10.0.0.5", country="Nepal")
        flag = check_network_risk(
            customer, "88.99.1.1", "Nepal", "Mobile Data",
            before_time="2026-02-20 12:00:00", db_path=temp_db,
        )
        assert flag is not None
        assert flag.severity == "Medium"

    def test_new_ip_and_country_flagged_high(self, temp_db, customer):
        _seed_history(temp_db, customer, n=10, ip="10.0.0.5", country="Nepal")
        flag = check_network_risk(
            customer, "88.99.1.1", "United Kingdom", "Mobile Data",
            before_time="2026-02-20 12:00:00", db_path=temp_db,
        )
        assert flag is not None
        assert flag.severity == "High"

    def test_insufficient_history_not_flagged(self, temp_db, customer):
        _seed_history(temp_db, customer, n=2, ip="10.0.0.5", country="Nepal")
        flag = check_network_risk(
            customer, "88.99.1.1", "United Kingdom", "Mobile Data",
            before_time="2026-02-20 12:00:00", db_path=temp_db,
        )
        assert flag is None

    def test_known_ip_not_flagged(self, temp_db, customer):
        _seed_history(temp_db, customer, n=10, ip="10.0.0.5", country="Nepal")
        flag = check_network_risk(
            customer, "10.0.0.5", "Nepal", "Mobile Data",
            before_time="2026-02-20 12:00:00", db_path=temp_db,
        )
        assert flag is None

    def test_no_ip_or_country_given_returns_none(self, temp_db, customer):
        _seed_history(temp_db, customer, n=10)
        flag = check_network_risk(
            customer, None, None, None,
            before_time="2026-02-20 12:00:00", db_path=temp_db,
        )
        assert flag is None
