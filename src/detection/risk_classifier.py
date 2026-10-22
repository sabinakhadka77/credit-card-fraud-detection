"""
src/detection/risk_classifier.py

Section 26 (Risk Classification): converts a fraud probability produced by
the active model into one of four risk levels — LOW / MEDIUM / HIGH /
CRITICAL — using thresholds that are READ FROM `app_settings` AT CALL TIME,
never hard-coded in this module. That is what lets the Settings screen
(Section 33A) change thresholds and have the very next transaction respect
them without restarting the app.

These thresholds are explicitly PROJECT-DEFINED for this academic system
(Section 26) — they are not an official banking/regulatory standard, and
the UI/documentation must not claim otherwise.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

from config.settings import DEFAULT_RISK_THRESHOLDS, RISK_LEVELS
from src.database import crud

DbPath = Optional[object]


@dataclass(frozen=True)
class RiskThresholds:
    """0 < low_max < medium_max < high_max < 1.

    probability  < low_max      -> LOW
    low_max      <= p < medium_max -> MEDIUM
    medium_max   <= p < high_max   -> HIGH
    p            >= high_max       -> CRITICAL
    """

    low_max: float
    medium_max: float
    high_max: float

    def validate(self) -> None:
        if not (0.0 < self.low_max < self.medium_max < self.high_max < 1.0):
            raise ValueError(
                "Risk thresholds must satisfy 0 < low_max < medium_max < high_max < 1 "
                f"(got low_max={self.low_max}, medium_max={self.medium_max}, "
                f"high_max={self.high_max}). Fix these on the Settings screen."
            )


def get_risk_thresholds(db_path: DbPath = None) -> RiskThresholds:
    """Read the current admin-configurable thresholds from `app_settings`
    (Section 33A). Falls back to config.settings.DEFAULT_RISK_THRESHOLDS
    only if a key is unexpectedly missing (e.g. a hand-built test DB that
    skipped schema seeding) so the engine never hard-fails for this reason.
    """
    low = float(
        crud.get_setting(
            "risk_threshold_low_max", str(DEFAULT_RISK_THRESHOLDS["low_max"]), db_path=db_path
        )
    )
    medium = float(
        crud.get_setting(
            "risk_threshold_medium_max", str(DEFAULT_RISK_THRESHOLDS["medium_max"]), db_path=db_path
        )
    )
    high = float(
        crud.get_setting(
            "risk_threshold_high_max", str(DEFAULT_RISK_THRESHOLDS["high_max"]), db_path=db_path
        )
    )
    thresholds = RiskThresholds(low_max=low, medium_max=medium, high_max=high)
    thresholds.validate()
    return thresholds


def classify_risk(
    fraud_probability: float,
    thresholds: Optional[RiskThresholds] = None,
    db_path: DbPath = None,
) -> str:
    """Map a fraud probability in [0, 1] to LOW / MEDIUM / HIGH / CRITICAL.

    Pass an already-fetched `thresholds` when classifying many transactions
    in a row (e.g. the Offline Simulator, Phase 8) to avoid re-reading
    `app_settings` on every single row; otherwise it is read fresh here.
    """
    if fraud_probability is None or not (0.0 <= fraud_probability <= 1.0):
        raise ValueError(f"fraud_probability must be within [0, 1], got {fraud_probability!r}.")

    t = thresholds or get_risk_thresholds(db_path=db_path)

    if fraud_probability < t.low_max:
        return "LOW"
    if fraud_probability < t.medium_max:
        return "MEDIUM"
    if fraud_probability < t.high_max:
        return "HIGH"
    return "CRITICAL"


# ---------------------------------------------------------------------------
# Risk level -> transaction workflow decision (Section 21's Live Monitor
# STATUS column: LOW -> APPROVED, MEDIUM -> REVIEW, CRITICAL -> ALERT).
# HIGH is treated the same as MEDIUM for the day-to-day decision (queued for
# human review) but, like CRITICAL, also opens a fraud case (Section 27)
# since "high-risk/critical" transactions both raise alerts.
# ---------------------------------------------------------------------------
RISK_TO_DECISION = {
    "LOW": "APPROVED",
    "MEDIUM": "REVIEW",
    "HIGH": "REVIEW",
    "CRITICAL": "ALERT",
}

# Section 27: risk levels that generate a fraud alert / open a fraud case.
ALERT_RISK_LEVELS = frozenset({"HIGH", "CRITICAL"})


def decision_for_risk(risk_level: str) -> str:
    """Transaction workflow decision for a given risk level (Section 21/24)."""
    if risk_level not in RISK_LEVELS:
        raise ValueError(f"Unknown risk_level {risk_level!r}. Must be one of {RISK_LEVELS}.")
    return RISK_TO_DECISION[risk_level]


def requires_alert(risk_level: str) -> bool:
    """Whether this risk level should raise a fraud alert / fraud case (Section 27)."""
    return risk_level in ALERT_RISK_LEVELS
