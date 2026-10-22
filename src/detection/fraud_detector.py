"""
src/detection/fraud_detector.py

Phase 7 — the ONE central fraud-detection engine (Section 15/20).

    Receive transaction
           |
        Validate
           |
    Identify customer
           |
    Prepare features / Apply preprocessing   (src.preprocessing.feature_engineering)
           |
    Load ACTIVE trained model                (Section 20A, src.models.predictor)
           |
        Predict -> fraud probability (ML score, stored UNCHANGED)
           |
    Compare against customer behavioral profile,
    check transaction velocity, device, and location  (Section 26A:
        src.detection.behavior_profile / src.detection.velocity)
           |
    Blend into a capped, weighted rule_score and build a plain-English
    "reasons" explanation list                          (Section 26A)
           |
    Assign risk level from rule_score                   (src.detection.risk_classifier)
           |
    Store transaction + prediction                       (src.database.crud)
           |
    Generate fraud alert if required                      (Section 27/28)

The model's own `fraud_probability` is stored and returned UNCHANGED — Model
Evaluation (Section 18/19) and reports must reflect the model's real
performance, never a rule-boosted number. Only the risk-LEVEL classification
(what the dashboard/alerts/investigation screens act on) uses the
rule-adjusted `rule_score`. Per config.settings.RULE_FLAG_WEIGHTS, the rule
weights are an explicitly PROJECT-DEFINED aggregation, not a statistically
calibrated one.

`process_transaction()` is the single function that a manual "New
Transaction" form submission, the Offline Transaction Simulator, and a
replayed sample-CSV row must ALL call (Section 15/41/49) — there is no
per-screen duplicate prediction logic anywhere else in the project. The
model is never retrained here; it is loaded (already-trained) purely for
inference (Section 20).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime
from typing import Optional

import pandas as pd

from config.settings import (
    CARD_AUTO_BLOCK_RISK_LEVELS,
    DEFAULT_ACTIVE_MODEL,
    RULE_ADJUSTMENT_CAP,
    RULE_FLAG_WEIGHTS,
    VELOCITY_SHORT_WINDOW_THRESHOLD_COUNT,
)
from src.database import crud
from src.detection.behavior_profile import (
    build_customer_profile,
    evaluate_transaction_against_profile,
    evaluate_travel_pattern,
)
from src.detection.network_risk import check_network_risk
from src.detection.risk_classifier import (
    RiskThresholds,
    classify_risk,
    decision_for_risk,
    get_risk_thresholds,
    requires_alert,
)
from src.detection.velocity import check_velocity, velocity_reason
from src.models.predictor import (
    FeatureMismatchError,
    ModelIntegrityError,
    ModelNotFoundError,
    UnsupportedModelSchemaError,
    predict_transaction,
)
from src.utils.logging_setup import get_logger

logger = get_logger()

DbPath = Optional[object]


# ---------------------------------------------------------------------------
# Errors (Section 36 — clear, user-readable messages; no raw tracebacks)
# ---------------------------------------------------------------------------

class TransactionValidationError(ValueError):
    """Raised when an incoming transaction fails validation before it ever
    reaches the model — invalid customer, invalid card, invalid amount,
    invalid date, etc. (Section 36). No transaction row is written for
    these; the caller (UI/simulator) should surface the message as-is."""


class DuplicateTransactionError(ValueError):
    """Raised when a supplied transaction_id already exists (Section 40)."""


class FraudDetectionError(RuntimeError):
    """Raised when validation passed but the detection engine itself could
    not produce a prediction (missing model, feature-schema mismatch,
    unsupported model schema — Section 36/41). Wraps the underlying
    predictor error with additional transaction context."""


# ---------------------------------------------------------------------------
# Result
# ---------------------------------------------------------------------------

@dataclass
class DetectionResult:
    transaction_id: str
    customer_id: str
    customer_name: str
    card_id: str
    amount: float
    transaction_time: str
    model_name: str
    fraud_probability: float
    prediction: int
    risk_level: str
    decision: str
    alert_generated: bool
    fraud_case_id: Optional[int] = None
    rule_score: float = 0.0
    reasons: list = field(default_factory=list)
    card_auto_blocked: bool = False


# ---------------------------------------------------------------------------
# Transaction ID generation
# ---------------------------------------------------------------------------

def generate_transaction_id(db_path: DbPath = None) -> str:
    """Generate a unique TXN###### id for manually entered / simulator-fed
    transactions that don't already carry one (e.g. from demo_transactions.csv,
    which supplies its own TXN##### ids)."""
    base = crud.count_transactions(db_path=db_path) + 1
    for offset in range(0, 100000):
        candidate = f"TXN{base + offset:06d}"
        if crud.get_transaction(candidate, db_path=db_path) is None:
            return candidate
    # Astronomically unlikely for an academic demo dataset, but keep a
    # deterministic fallback rather than looping forever.
    return f"TXN{datetime.now().strftime('%Y%m%d%H%M%S%f')}"


# ---------------------------------------------------------------------------
# Validation (Section 36: invalid customer / invalid amount / invalid card)
# ---------------------------------------------------------------------------

def _validate_and_resolve(
    customer_id: str,
    card_id: str,
    amount: float,
    transaction_time,
    db_path: DbPath,
) -> tuple[dict, dict, float, str]:
    if not customer_id:
        raise TransactionValidationError("A customer must be selected for this transaction.")
    customer = crud.get_customer(customer_id, db_path=db_path)
    if customer is None:
        raise TransactionValidationError(f"Unknown customer '{customer_id}'.")
    if customer["status"] != "active":
        raise TransactionValidationError(
            f"Customer '{customer['full_name']}' ({customer_id}) is not active; "
            "transactions cannot be processed for an inactive account."
        )

    if not card_id:
        raise TransactionValidationError("A card must be selected for this transaction.")
    card = crud.get_card(card_id, db_path=db_path)
    if card is None:
        raise TransactionValidationError(f"Unknown card '{card_id}'.")
    if card["customer_id"] != customer_id:
        raise TransactionValidationError(
            f"Card '{card_id}' does not belong to customer '{customer_id}'."
        )

    try:
        amount_val = float(amount)
    except (TypeError, ValueError):
        raise TransactionValidationError(f"Invalid transaction amount: {amount!r}.")
    if not (amount_val > 0) or amount_val != amount_val:  # NaN check via self-inequality
        raise TransactionValidationError(
            f"Invalid transaction amount: {amount!r}. Amount must be a positive number."
        )

    ts = pd.to_datetime(transaction_time, errors="coerce")
    if ts is None or pd.isna(ts):
        raise TransactionValidationError(f"Invalid transaction date/time: {transaction_time!r}.")
    ts_str = ts.strftime("%Y-%m-%d %H:%M:%S")

    return customer, card, amount_val, ts_str


# ---------------------------------------------------------------------------
# The central engine
# ---------------------------------------------------------------------------

def get_active_model_key(db_path: DbPath = None) -> str:
    """The single model designated for live inference (Section 20A),
    changeable at runtime from Settings and persisted in `app_settings`."""
    return crud.get_setting("active_model", DEFAULT_ACTIVE_MODEL, db_path=db_path)


def process_transaction(
    customer_id: str,
    card_id: str,
    amount: float,
    transaction_time,
    merchant: str = "",
    merchant_category: str = "Other",
    location: str = "Unknown",
    transaction_type: str = "POS",
    device: str = "POS Terminal",
    ip_address: Optional[str] = None,
    country: Optional[str] = None,
    network_type: Optional[str] = None,
    transaction_id: Optional[str] = None,
    source_time: Optional[str] = None,
    model_key: Optional[str] = None,
    thresholds: Optional[RiskThresholds] = None,
    db_path: DbPath = None,
) -> DetectionResult:
    """Run ONE transaction through the full detection pipeline and persist
    the result. Used identically by:

      * the manual "New Transaction" form (Section 24),
      * the Offline Transaction Simulator, one CSV row per tick (Section 22),
      * the Live Transaction Monitor (Section 21).

    Raises TransactionValidationError / DuplicateTransactionError for bad
    input (nothing is written to the database), or FraudDetectionError if
    validation passed but the model could not produce a prediction (Section
    36) — in both cases the caller gets a clear message, never a raw
    traceback, and no partially-written transaction is left behind.
    """
    customer, card, amount_val, ts_str = _validate_and_resolve(
        customer_id, card_id, amount, transaction_time, db_path
    )

    txn_id = transaction_id or generate_transaction_id(db_path=db_path)
    if crud.get_transaction(txn_id, db_path=db_path) is not None:
        raise DuplicateTransactionError(f"Transaction '{txn_id}' already exists.")

    active_model = model_key or get_active_model_key(db_path=db_path)

    raw_transaction = {
        "amount": amount_val,
        "transaction_time": ts_str,
        "merchant_category": merchant_category or "Other",
        "location": location or "Unknown",
        "device": device or "Unknown",
        "transaction_type": transaction_type or "Other",
    }

    try:
        pred = predict_transaction(active_model, raw_transaction)
    except (ModelNotFoundError, FeatureMismatchError, UnsupportedModelSchemaError, ModelIntegrityError) as exc:
        logger.error("Fraud detection failed for prepared transaction %s: %s", txn_id, exc)
        raise FraudDetectionError(
            f"Could not evaluate transaction against model '{active_model}': {exc}"
        ) from exc

    fraud_probability = pred["fraud_probability"]
    prediction = pred["prediction"]

    # --- Customer behavioral profiling + velocity + device/location/network
    # (Section 26A / doc items 2, 3). All computed from history strictly
    # BEFORE this transaction is written, so nothing is ever compared
    # against itself. Each flag carries a qualitative severity (Medium/
    # High/Critical) purely for the human-readable explanation below —
    # severity does NOT change the weighted rule_score math, which still
    # uses the flat, documented per-category weights in
    # config.settings.RULE_FLAG_WEIGHTS regardless of severity.
    # ---------------------------------------------------------------------
    ts_dt = pd.to_datetime(ts_str)
    flag_types: set[str] = set()
    categorized_flags: list[tuple[str, str, str]] = []  # (flag_type, severity, reason)

    profile = build_customer_profile(customer_id, before_time=ts_str, db_path=db_path)
    for flag_type, reason in evaluate_transaction_against_profile(
        profile, amount_val, ts_dt, merchant_category or "Other",
        location=location or "Unknown", device=device or "Unknown",
    ):
        flag_types.add(flag_type)
        if flag_type == "amount" and profile.avg_amount > 0:
            ratio = amount_val / profile.avg_amount
            severity = "Critical" if ratio >= 6 else "High" if ratio >= 4 else "Medium"
        else:
            severity = "Medium"
        categorized_flags.append((flag_type, severity, reason))

    travel_flag = evaluate_travel_pattern(customer_id, location or "Unknown", ts_dt, db_path=db_path)
    if travel_flag is not None:
        flag_type, reason = travel_flag
        flag_types.add(flag_type)
        categorized_flags.append((flag_type, "High", reason))  # impossible-travel is a strong signal

    velocity = check_velocity(customer_id, as_of=ts_dt, db_path=db_path)
    v_reason = velocity_reason(velocity)
    if v_reason:
        flag_types.add("velocity")
        short_ratio = velocity.transactions_last_short_window / max(1, VELOCITY_SHORT_WINDOW_THRESHOLD_COUNT)
        v_severity = "Critical" if short_ratio >= 2 else "High" if short_ratio >= 1.5 else "Medium"
        categorized_flags.append(("velocity", v_severity, v_reason))

    network_flag = check_network_risk(
        customer_id, ip_address, country, network_type, before_time=ts_str, db_path=db_path
    )
    if network_flag is not None:
        flag_types.add(network_flag.flag_type)
        categorized_flags.append((network_flag.flag_type, network_flag.severity, network_flag.reason))

    # Each DISTINCT flag type contributes its own project-defined weight
    # (config.settings.RULE_FLAG_WEIGHTS) once, capped overall at
    # RULE_ADJUSTMENT_CAP — see the module docstring for why this is
    # explicitly not a statistically calibrated score.
    rule_adjustment = min(RULE_ADJUSTMENT_CAP, sum(RULE_FLAG_WEIGHTS.get(f, 0.0) for f in flag_types))
    rule_score = min(1.0, fraud_probability + rule_adjustment)

    t = thresholds or get_risk_thresholds(db_path=db_path)
    risk_level = classify_risk(rule_score, thresholds=t)
    decision = decision_for_risk(risk_level)

    # --- Build the final "why was this flagged" explanation (doc items 1,
    # 8, 14): an explicit ML-vs-rule-engine breakdown first, then each
    # triggered rule with its category and severity — e.g. "Amount anomaly
    # (High): ..." — matching the doc's example format directly.
    reasons: list[str] = [
        f"ML Model ({active_model.replace('_', ' ').title()}): {fraud_probability * 100:.1f}% fraud probability"
        f" ({'flags as likely fraud' if prediction == 1 else 'does not flag as fraud on its own'})",
        f"Rule Engine: {len(categorized_flags)} rule(s) triggered"
        + (f" (+{rule_adjustment * 100:.0f} points toward risk score, capped)" if categorized_flags else ""),
    ]
    _CATEGORY_LABELS = {
        "amount": "Amount anomaly", "velocity": "Velocity anomaly", "merchant": "Merchant anomaly",
        "time": "Time anomaly", "device": "Device anomaly", "location": "Location anomaly",
        "network": "Network anomaly",
    }
    for flag_type, severity, reason in categorized_flags:
        label = _CATEGORY_LABELS.get(flag_type, flag_type.title())
        reasons.append(f"{label} ({severity}): {reason}")

    # --- Store transaction + prediction (Section 20: DB storage comes after
    # the decision is made, per the block diagram) ---------------------
    crud.create_transaction(
        transaction_id=txn_id,
        customer_id=customer_id,
        card_id=card_id,
        amount=amount_val,
        transaction_time=ts_str,
        merchant=merchant,
        merchant_category=merchant_category or "Other",
        location=location or "Unknown",
        transaction_type=transaction_type or "Other",
        device=device or "Unknown",
        ip_address=ip_address,
        country=country,
        network_type=network_type,
        status=decision,
        source_time=source_time,
        db_path=db_path,
    )
    crud.create_fraud_prediction(
        transaction_id=txn_id,
        model_name=active_model,
        prediction=prediction,
        fraud_probability=fraud_probability,
        rule_score=rule_score,
        reasons=reasons,
        risk_level=risk_level,
        db_path=db_path,
    )

    # --- Automatic card blocking (doc item 4): a CRITICAL transaction
    # blocks the card immediately, before any human investigates. Reversed
    # automatically if an investigator later marks the resulting case a
    # false positive (src.detection.investigation.mark_false_positive).
    # ---------------------------------------------------------------------
    card_auto_blocked = False
    if risk_level in CARD_AUTO_BLOCK_RISK_LEVELS and card["status"] == "active":
        crud.update_card_status(card_id, "blocked", db_path=db_path)
        crud.add_audit_log(
            "system", "AUTO_BLOCK_CARD", "card", card_id,
            f"Card automatically blocked after a {risk_level} risk transaction ({txn_id})",
            old_value="active", new_value="blocked", db_path=db_path,
        )
        card_auto_blocked = True
        reasons.append(f"Card ending {card['last_four_digits']} was automatically blocked pending investigation.")
        logger.warning("AUTO-BLOCKED card %s after CRITICAL transaction %s.", card_id, txn_id)

    # --- Fraud alert / case (Section 27/28) -----------------------------
    alert_generated = requires_alert(risk_level)
    case_id = None
    if alert_generated:
        case_id = crud.create_fraud_case(
            transaction_id=txn_id,
            customer_id=customer_id,
            fraud_probability=fraud_probability,
            risk_level=risk_level,
            source="ML_DETECTED",
            reasons=reasons,
            model_prediction=prediction,
            db_path=db_path,
        )
        logger.warning(
            "FRAUD ALERT: txn=%s customer=%s amount=%.2f probability=%.4f rule_score=%.4f risk=%s case_id=%s",
            txn_id, customer["full_name"], amount_val, fraud_probability, rule_score, risk_level, case_id,
        )
    else:
        logger.info(
            "Transaction processed: txn=%s customer=%s amount=%.2f probability=%.4f rule_score=%.4f risk=%s decision=%s",
            txn_id, customer["full_name"], amount_val, fraud_probability, rule_score, risk_level, decision,
        )

    return DetectionResult(
        transaction_id=txn_id,
        customer_id=customer_id,
        customer_name=customer["full_name"],
        card_id=card_id,
        amount=amount_val,
        transaction_time=ts_str,
        model_name=active_model,
        fraud_probability=fraud_probability,
        prediction=prediction,
        risk_level=risk_level,
        decision=decision,
        alert_generated=alert_generated,
        fraud_case_id=case_id,
        rule_score=rule_score,
        reasons=reasons,
        card_auto_blocked=card_auto_blocked,
    )
