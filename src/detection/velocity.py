"""
src/detection/velocity.py

Transaction velocity detection (doc item 4) — a simple, explainable rule,
not another ML model: how many transactions has this customer made in the
last few minutes / the last hour, right before the transaction currently
being evaluated? A stolen card is typically used repeatedly and quickly,
so a burst of transactions in a short window is a strong signal on its
own, independent of any single transaction's amount.

Computed with plain SQL/Python over `transactions`, per Section 5/26A —
deliberately NOT another trained model.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import pandas as pd

from config.settings import (
    VELOCITY_LONG_WINDOW_MINUTES,
    VELOCITY_LONG_WINDOW_THRESHOLD_COUNT,
    VELOCITY_SHORT_WINDOW_MINUTES,
    VELOCITY_SHORT_WINDOW_THRESHOLD_COUNT,
)
from src.database import crud

DbPath = Optional[object]


@dataclass
class VelocityResult:
    transactions_last_short_window: int
    amount_last_short_window: float
    transactions_last_long_window: int
    amount_last_long_window: float
    is_high_velocity: bool
    short_window_minutes: int = VELOCITY_SHORT_WINDOW_MINUTES
    long_window_minutes: int = VELOCITY_LONG_WINDOW_MINUTES


def check_velocity(
    customer_id: str,
    as_of,
    db_path: DbPath = None,
) -> VelocityResult:
    """Look back from `as_of` (the transaction time currently being
    evaluated) over this customer's own transaction history and count how
    many transactions/how much amount fell within the short (default 5
    min) and long (default 1 hour) windows immediately preceding it."""
    as_of_ts = pd.to_datetime(as_of)
    as_of_str = as_of_ts.strftime("%Y-%m-%d %H:%M:%S")

    # The long window is always >= the short window, so one history pull
    # (bounded to the long window's lookback) covers both counts.
    history = crud.list_customer_transactions_before(
        customer_id, before_time=as_of_str, limit=500, db_path=db_path
    )

    short_cutoff = as_of_ts - pd.Timedelta(minutes=VELOCITY_SHORT_WINDOW_MINUTES)
    long_cutoff = as_of_ts - pd.Timedelta(minutes=VELOCITY_LONG_WINDOW_MINUTES)

    short_count = 0
    short_amount = 0.0
    long_count = 0
    long_amount = 0.0
    for txn in history:
        txn_time = pd.to_datetime(txn["transaction_time"])
        if txn_time < long_cutoff:
            break  # history is DESC, so nothing further back matters
        long_count += 1
        long_amount += txn["amount"]
        if txn_time >= short_cutoff:
            short_count += 1
            short_amount += txn["amount"]

    is_high_velocity = (
        short_count >= VELOCITY_SHORT_WINDOW_THRESHOLD_COUNT
        or long_count >= VELOCITY_LONG_WINDOW_THRESHOLD_COUNT
    )

    return VelocityResult(
        transactions_last_short_window=short_count,
        amount_last_short_window=short_amount,
        transactions_last_long_window=long_count,
        amount_last_long_window=long_amount,
        is_high_velocity=is_high_velocity,
    )


def velocity_reason(result: VelocityResult) -> Optional[str]:
    """A plain-English explanation string for the reasons list (Section
    26A "Why was this transaction flagged?"), or None if velocity was
    normal."""
    if result.transactions_last_short_window >= VELOCITY_SHORT_WINDOW_THRESHOLD_COUNT:
        return (
            f"High transaction velocity: {result.transactions_last_short_window} "
            f"transaction(s) in the last {result.short_window_minutes} minute(s)"
        )
    if result.transactions_last_long_window >= VELOCITY_LONG_WINDOW_THRESHOLD_COUNT:
        return (
            f"High transaction velocity: {result.transactions_last_long_window} "
            f"transaction(s) in the last {result.long_window_minutes // 60}h"
            if result.long_window_minutes % 60 == 0
            else (
                f"High transaction velocity: {result.transactions_last_long_window} "
                f"transaction(s) in the last {result.long_window_minutes} minute(s)"
            )
        )
    return None
