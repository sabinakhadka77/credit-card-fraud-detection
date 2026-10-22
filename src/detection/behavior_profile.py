"""
src/detection/behavior_profile.py

Customer behavioral profiling (doc items 2, 5) — the question the raw ML
score alone can't answer: "Is this transaction abnormal for THIS
particular customer?"

A profile is built entirely from a customer's OWN transaction history at
prediction time (never stored/duplicated, so it can never go stale) and
covers exactly what the recommendation doc asked for:

    average transaction amount        typical merchant categories
    maximum "normal" amount           typical locations
    transactions per day              typical active hours
    known devices                     previous fraud count

`evaluate_transaction_against_profile()` then compares ONE new transaction
against that profile and returns a list of (flag_type, plain-English
reason) pairs — flag_type matches a key in config.settings.RULE_FLAG_WEIGHTS
so the caller (fraud_detector) can turn flags into a weighted, capped rule
adjustment on top of the model's own score. These are simple, explainable,
project-defined rules — not a second statistical model.

With too little history (< MIN_HISTORY_FOR_PROFILE transactions) a
customer's profile is unreliable, so amount/merchant/time/device anomaly
checks are skipped entirely rather than guessed — a brand-new customer's
first transaction is never penalized just for being their first.
"""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass, field
from typing import Optional

import pandas as pd

from config.settings import (
    AMOUNT_ANOMALY_MULTIPLIER,
    IMPOSSIBLE_TRAVEL_WINDOW_MINUTES,
    KNOWN_DEVICE_HISTORY_WINDOW,
    MIN_HISTORY_FOR_PROFILE,
)
from src.database import crud

DbPath = Optional[object]


@dataclass
class CustomerProfile:
    customer_id: str
    history_count: int
    has_sufficient_history: bool

    avg_amount: float = 0.0
    max_normal_amount: float = 0.0
    min_observed_amount: float = 0.0
    max_observed_amount: float = 0.0

    avg_transactions_per_day: float = 0.0

    typical_merchant_categories: set = field(default_factory=set)
    typical_locations: set = field(default_factory=set)

    typical_hours: set = field(default_factory=set)  # hour-of-day (0-23) seen in history

    known_devices: set = field(default_factory=set)

    previous_fraud_count: int = 0

    def summary_lines(self) -> list[str]:
        """Human-readable profile summary for the Customers screen (Section
        30) — mirrors the doc's example "Customer: CUST001 / Average
        transaction: Rs. 4,250 / ..." block."""
        if not self.has_sufficient_history:
            return [
                f"Not enough transaction history yet ({self.history_count} transaction(s); "
                f"{MIN_HISTORY_FOR_PROFILE} needed) to build a reliable behavioral profile."
            ]
        hours_desc = (
            f"{min(self.typical_hours):02d}:00\u2013{max(self.typical_hours):02d}:59"
            if self.typical_hours
            else "n/a"
        )
        return [
            f"Average transaction: {self.avg_amount:,.2f}",
            f"Typical range: {self.min_observed_amount:,.2f} \u2013 {self.max_observed_amount:,.2f}",
            f"\"Normal\" ceiling (flag above): {self.max_normal_amount:,.2f}",
            f"Average transactions/day: {self.avg_transactions_per_day:.1f}",
            f"Typical merchant categories: {', '.join(sorted(self.typical_merchant_categories)) or 'n/a'}",
            f"Typical locations: {', '.join(sorted(self.typical_locations)) or 'n/a'}",
            f"Typical active hours: {hours_desc}",
            f"Known devices: {len(self.known_devices)}",
            f"Previous confirmed fraud cases: {self.previous_fraud_count}",
        ]


def build_customer_profile(
    customer_id: str,
    before_time: Optional[str] = None,
    db_path: DbPath = None,
) -> CustomerProfile:
    """Compute a customer's behavioral profile from their transaction
    history strictly before `before_time` (defaults to "now", i.e. all
    history) — always live-computed, never cached/stored (Section 42)."""
    before = before_time or pd.Timestamp.now().strftime("%Y-%m-%d %H:%M:%S")
    history = crud.list_customer_transactions_before(
        customer_id, before_time=before, limit=1000, db_path=db_path
    )
    previous_fraud_count = crud.count_confirmed_fraud_for_customer(customer_id, db_path=db_path)

    n = len(history)
    has_sufficient = n >= MIN_HISTORY_FOR_PROFILE
    if n == 0:
        return CustomerProfile(
            customer_id=customer_id, history_count=0, has_sufficient_history=False,
            previous_fraud_count=previous_fraud_count,
        )

    amounts = [h["amount"] for h in history]
    avg_amount = sum(amounts) / n

    categories = Counter(h["merchant_category"] for h in history if h.get("merchant_category"))
    locations = Counter(h["location"] for h in history if h.get("location"))
    hours = {pd.to_datetime(h["transaction_time"]).hour for h in history}

    recent_for_devices = history[:KNOWN_DEVICE_HISTORY_WINDOW]
    known_devices = {h["device"] for h in recent_for_devices if h.get("device")}

    timestamps = pd.to_datetime([h["transaction_time"] for h in history])
    span_days = max((timestamps.max() - timestamps.min()).total_seconds() / 86400.0, 1.0)
    avg_per_day = n / span_days

    return CustomerProfile(
        customer_id=customer_id,
        history_count=n,
        has_sufficient_history=has_sufficient,
        avg_amount=avg_amount,
        max_normal_amount=avg_amount * AMOUNT_ANOMALY_MULTIPLIER,
        min_observed_amount=min(amounts),
        max_observed_amount=max(amounts),
        avg_transactions_per_day=avg_per_day,
        typical_merchant_categories=set(categories.keys()),
        typical_locations=set(locations.keys()),
        typical_hours=hours,
        known_devices=known_devices,
        previous_fraud_count=previous_fraud_count,
    )


def evaluate_transaction_against_profile(
    profile: CustomerProfile,
    amount: float,
    transaction_time,
    merchant_category: str,
    location: Optional[str] = None,
    device: Optional[str] = None,
) -> list[tuple[str, str]]:
    """Compare ONE new transaction against `profile`. Returns a list of
    (flag_type, reason) pairs, flag_type being one of the
    config.settings.RULE_FLAG_WEIGHTS keys ('amount', 'merchant', 'time',
    'device') so the caller can weight each flag consistently. Velocity and
    location/impossible-travel are evaluated separately (see velocity.py
    and evaluate_travel_pattern() below) since they need more than just
    the aggregate profile."""
    if not profile.has_sufficient_history:
        return []

    flags: list[tuple[str, str]] = []
    ts = pd.to_datetime(transaction_time)

    if profile.avg_amount > 0 and amount > profile.max_normal_amount:
        ratio = amount / profile.avg_amount
        flags.append((
            "amount",
            f"Transaction amount is {ratio:.1f}\u00d7 this customer's average "
            f"({amount:,.2f} vs. average {profile.avg_amount:,.2f})",
        ))

    if merchant_category and profile.typical_merchant_categories and (
        merchant_category not in profile.typical_merchant_categories
    ):
        flags.append((
            "merchant",
            f"Merchant category '{merchant_category}' is unusual for this customer",
        ))

    if profile.typical_hours and ts.hour not in profile.typical_hours:
        flags.append((
            "time",
            f"Transaction occurred at {ts.strftime('%H:%M')}, outside this customer's "
            "normal active hours",
        ))

    if device and profile.known_devices and device not in profile.known_devices:
        flags.append((
            "device",
            f"New device detected for this customer: '{device}' has not been seen before",
        ))

    if location and profile.typical_locations and location not in profile.typical_locations:
        flags.append((
            "location",
            f"Location '{location}' has not been seen before for this customer",
        ))

    return flags


def evaluate_travel_pattern(
    customer_id: str,
    current_location: Optional[str],
    current_time,
    db_path: DbPath = None,
) -> Optional[tuple[str, str]]:
    """Section 5-style location-anomaly check: compare this transaction's
    location against the customer's SINGLE most recent prior transaction.
    A location change within IMPOSSIBLE_TRAVEL_WINDOW_MINUTES is flagged as
    an "impossible/very unlikely travel" pattern. This is a simple
    same-customer, consecutive-transaction rule — not real GPS/geodistance-
    based travel-time modelling — and is skipped when there's no prior
    transaction to compare against or no location on either side."""
    if not current_location:
        return None

    ts = pd.to_datetime(current_time)
    ts_str = ts.strftime("%Y-%m-%d %H:%M:%S")
    prior = crud.list_customer_transactions_before(
        customer_id, before_time=ts_str, limit=1, db_path=db_path
    )
    if not prior:
        return None

    prev = prior[0]
    prev_location = prev.get("location")
    if not prev_location or prev_location == current_location:
        return None

    prev_time = pd.to_datetime(prev["transaction_time"])
    minutes_elapsed = (ts - prev_time).total_seconds() / 60.0
    if 0 <= minutes_elapsed <= IMPOSSIBLE_TRAVEL_WINDOW_MINUTES:
        return (
            "location",
            f"Location changed from '{prev_location}' to '{current_location}' in "
            f"{minutes_elapsed:.0f} minute(s) \u2014 unlikely/impossible travel time",
        )

    # A location that's simply new to this customer's overall history (but
    # not necessarily an impossible-travel jump) is a softer signal, still
    # worth surfacing via the aggregate profile's typical_locations check
    # in evaluate_transaction_against_profile(); nothing further here.
    return None
