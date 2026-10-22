"""
src/detection/network_risk.py

Doc item 3 — a simple, LOCAL network-risk layer (no external VPN/geo-IP
API, per the doc's own guidance that this isn't needed for a semester
project): given a transaction's ip_address/country/network_type, decide
whether the network context itself is a fraud signal, independent of the
transaction's amount/time/merchant.

Rules, in order of severity:
    1. ip_address matches a locally-maintained blocklist  -> Critical
    2. network_type is VPN / Proxy / Public WiFi           -> High
    3. ip_address (or country) never seen before for this
       customer, AND the customer has enough history to
       know what's normal for them                          -> Medium
    4. otherwise (known IP/country, or a trusted network
       type, or too little history to judge)                -> no flag

This mirrors src/detection/behavior_profile.py's shape (a profile built
from the customer's own transaction history) but is kept as its own
module since "network risk" is a conceptually distinct signal from
amount/time/merchant behavioral anomalies.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

from config.settings import (
    BLOCKED_IP_PREFIXES,
    MIN_HISTORY_FOR_PROFILE,
    NETWORK_HIGH_RISK_TYPES,
)
from src.database import crud

DbPath = Optional[object]


@dataclass
class NetworkRiskFlag:
    flag_type: str  # always "network" -- matches config.settings.RULE_FLAG_WEIGHTS
    severity: str    # "Medium" | "High" | "Critical"
    reason: str


def _is_blocked(ip_address: Optional[str]) -> bool:
    if not ip_address:
        return False
    return any(ip_address.startswith(prefix) for prefix in BLOCKED_IP_PREFIXES)


def check_network_risk(
    customer_id: str,
    ip_address: Optional[str],
    country: Optional[str],
    network_type: Optional[str],
    before_time: str,
    db_path: DbPath = None,
) -> Optional[NetworkRiskFlag]:
    """Returns a NetworkRiskFlag if this transaction's network context is
    a fraud signal, or None if it looks normal (or there isn't enough
    information/history to judge either way)."""
    if _is_blocked(ip_address):
        return NetworkRiskFlag(
            "network", "Critical",
            f"IP address {ip_address} is on the locally-maintained blocklist",
        )

    if network_type and network_type in NETWORK_HIGH_RISK_TYPES:
        return NetworkRiskFlag(
            "network", "High",
            f"Network type '{network_type}' is high-risk (VPN/proxy/public network)",
        )

    if not ip_address and not country:
        return None  # nothing else to evaluate

    history = crud.list_customer_transactions_before(
        customer_id, before_time=before_time, limit=200, db_path=db_path
    )
    if len(history) < MIN_HISTORY_FOR_PROFILE:
        return None  # too little history to know what's "normal" yet

    known_ips = {h["ip_address"] for h in history if h.get("ip_address")}
    known_countries = {h["country"] for h in history if h.get("country")}

    if ip_address and known_ips and ip_address not in known_ips:
        if country and known_countries and country not in known_countries:
            return NetworkRiskFlag(
                "network", "High",
                f"Transaction from a new IP AND a new country ('{country}') for this customer",
            )
        return NetworkRiskFlag(
            "network", "Medium",
            "Transaction from an IP address not seen before for this customer",
        )

    if country and known_countries and country not in known_countries:
        return NetworkRiskFlag(
            "network", "Medium",
            f"Transaction from a country ('{country}') not seen before for this customer",
        )

    return None
