"""
src/detection/investigation.py

Phase 9 — the fraud investigation workflow (Section 28), sitting on top of
the raw fraud_cases / fraud_case_notes CRUD (src/database/crud.py) the same
way fraud_detector.py (Phase 7) sits on top of the transactions CRUD: crud
knows how to read/write rows, this module knows the RULES.

    Fraud Case created (Section 27, by fraud_detector on a HIGH/CRITICAL
    prediction)
              |
    Pending            <- every new case starts here (Section 10 default)
              |
    Under Review        <- an investigator opens it
              |
        +-----+-----+
        |           |
    Confirmed    False
     Fraud       Positive
        |           |
        +-----+-----+
              |
          Resolved      <- terminal

This exact five-status vocabulary (Pending / Under Review / Confirmed
Fraud / False Positive / Resolved) matches the CHECK constraint on
fraud_cases.status in src/database/schema.py; Section 28's OPEN /
UNDER_REVIEW / CONFIRMED_FRAUD / FALSE_POSITIVE / RESOLVED naming is the
same workflow with underscored, all-caps identifiers -- this module uses
the schema's own spelling everywhere so there is exactly one status
vocabulary in the codebase, not two that have to be kept in sync.

Every status change AND every free-text note is written to
`fraud_case_notes` -- timestamped and attributed to the investigator who
made it (Section 10/28), never overwriting a single free-text field. The
bare `fraud_cases.investigator_notes` column is kept only as a short
"latest note" convenience column for list views; the audit trail of record
is always `fraud_case_notes` / list_notes_for_case().

Investigation actions are admin-only (Section 9/28): every function here
that mutates a case requires an `investigator_username` that resolves to
an active admin user, and raises a clear, user-readable error otherwise
(Section 36) rather than silently trusting whatever the caller passes in.
The GUI layer (Phase 10) is expected to pass session_manager.current_user's
username, never a value typed into a form.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional

from src.database import crud
from src.utils.logging_setup import get_logger

DbPath = Optional[object]

logger = get_logger()


# ---------------------------------------------------------------------------
# Status vocabulary (Section 28) -- must match schema.py's CHECK constraint
# ---------------------------------------------------------------------------

STATUS_PENDING = "Pending"
STATUS_UNDER_REVIEW = "Under Review"
STATUS_CONFIRMED_FRAUD = "Confirmed Fraud"
STATUS_FALSE_POSITIVE = "False Positive"
STATUS_RESOLVED = "Resolved"

CASE_STATUSES = (
    STATUS_PENDING,
    STATUS_UNDER_REVIEW,
    STATUS_CONFIRMED_FRAUD,
    STATUS_FALSE_POSITIVE,
    STATUS_RESOLVED,
)

# Terminal states have no further transitions.
ALLOWED_TRANSITIONS: dict[str, tuple[str, ...]] = {
    STATUS_PENDING: (STATUS_UNDER_REVIEW,),
    STATUS_UNDER_REVIEW: (STATUS_CONFIRMED_FRAUD, STATUS_FALSE_POSITIVE),
    STATUS_CONFIRMED_FRAUD: (STATUS_RESOLVED,),
    STATUS_FALSE_POSITIVE: (STATUS_RESOLVED,),
    STATUS_RESOLVED: (),
}


def allowed_next_statuses(current_status: str) -> tuple[str, ...]:
    """What a case in `current_status` may legally move to next -- the set
    a Phase 10 status dropdown should offer, so the UI can't even present
    an illegal transition."""
    if current_status not in ALLOWED_TRANSITIONS:
        raise ValueError(f"Unknown case status {current_status!r}. Must be one of {CASE_STATUSES}.")
    return ALLOWED_TRANSITIONS[current_status]


# ---------------------------------------------------------------------------
# Errors (Section 36 -- clear, user-readable messages; no raw tracebacks)
# ---------------------------------------------------------------------------

class CaseNotFoundError(ValueError):
    """Raised when a case_id doesn't exist."""


class InvalidStatusTransitionError(ValueError):
    """Raised when the requested status change isn't a legal move from the
    case's current status (e.g. Pending -> Resolved, skipping review)."""


class InvestigatorNotAuthorizedError(ValueError):
    """Raised when investigator_username doesn't resolve to an active admin
    user (Section 9/28 -- investigation is admin-only)."""


class EmptyNoteError(ValueError):
    """Raised when a note/resolution comment is blank -- an audit trail
    entry that says nothing isn't useful and shouldn't be recorded."""


class TransactionNotFoundError(ValueError):
    """Raised when a transaction_id doesn't exist (customer fraud reporting)."""


class ReportNotAuthorizedError(ValueError):
    """Raised when a customer tries to report a transaction that isn't
    their own -- a customer may only ever report THEIR OWN transactions
    (Section 9/30 role enforcement applies to reporting too)."""


# ---------------------------------------------------------------------------
# Aggregated case view (Section 28: "View transaction / customer /
# transaction history / prediction" from a single investigation screen)
# ---------------------------------------------------------------------------

@dataclass
class CaseDetail:
    case: dict
    transaction: Optional[dict]
    customer: Optional[dict]
    predictions: list[dict] = field(default_factory=list)
    notes: list[dict] = field(default_factory=list)
    customer_recent_transactions: list[dict] = field(default_factory=list)

    @property
    def latest_prediction(self) -> Optional[dict]:
        return self.predictions[-1] if self.predictions else None


def get_case_detail(case_id: int, recent_transaction_limit: int = 10, db_path: DbPath = None) -> CaseDetail:
    """Everything an investigator needs to review one case in one call:
    the case itself, the flagged transaction, the customer, every model
    prediction made for that transaction, the full note audit trail, and
    the customer's other recent transactions for behavioural context
    (Section 25/28)."""
    case = crud.get_fraud_case(case_id, db_path=db_path)
    if case is None:
        raise CaseNotFoundError(f"Fraud case #{case_id} does not exist.")

    transaction = crud.get_transaction(case["transaction_id"], db_path=db_path)
    customer = crud.get_customer(case["customer_id"], db_path=db_path)
    predictions = crud.list_predictions_for_transaction(case["transaction_id"], db_path=db_path)
    notes = crud.list_notes_for_case(case_id, db_path=db_path)
    recent_txns = crud.list_transactions(
        customer_id=case["customer_id"], limit=recent_transaction_limit, db_path=db_path
    )

    return CaseDetail(
        case=case,
        transaction=transaction,
        customer=customer,
        predictions=predictions,
        notes=notes,
        customer_recent_transactions=recent_txns,
    )


def list_cases(
    status: Optional[str] = None, customer_id: Optional[str] = None, db_path: DbPath = None
) -> list[dict]:
    """Fraud case list (Section 28), each row enriched with the customer's
    display name and the flagged transaction's amount so a list screen
    never has to show a bare customer_id/transaction_id (Section 7)."""
    cases = crud.list_fraud_cases(status=status, customer_id=customer_id, db_path=db_path)
    enriched = []
    for c in cases:
        customer = crud.get_customer(c["customer_id"], db_path=db_path)
        transaction = crud.get_transaction(c["transaction_id"], db_path=db_path)
        enriched.append(
            {
                **c,
                "customer_name": customer["full_name"] if customer else c["customer_id"],
                "transaction_amount": transaction["amount"] if transaction else None,
            }
        )
    return enriched


# ---------------------------------------------------------------------------
# Authorization
# ---------------------------------------------------------------------------

def _validate_investigator(investigator_username: str, db_path: DbPath) -> dict:
    if not investigator_username or not investigator_username.strip():
        raise InvestigatorNotAuthorizedError("An investigator must be identified to perform this action.")
    user = crud.get_user_by_username(investigator_username, db_path=db_path)
    if user is None:
        raise InvestigatorNotAuthorizedError(f"Unknown user '{investigator_username}'.")
    if user["role"] != "admin":
        raise InvestigatorNotAuthorizedError(
            f"User '{investigator_username}' is not an admin/bank officer and cannot investigate fraud cases."
        )
    if user["status"] != "active":
        raise InvestigatorNotAuthorizedError(f"User '{investigator_username}' is not an active account.")
    return user


# ---------------------------------------------------------------------------
# Mutating actions -- every one of these appends to fraud_case_notes
# (Section 10/28: timestamped, attributed, never overwritten)
# ---------------------------------------------------------------------------

def add_note(case_id: int, investigator_username: str, note_text: str, db_path: DbPath = None) -> dict:
    """Add a free-text investigation note without changing status."""
    case = crud.get_fraud_case(case_id, db_path=db_path)
    if case is None:
        raise CaseNotFoundError(f"Fraud case #{case_id} does not exist.")
    _validate_investigator(investigator_username, db_path)

    text = (note_text or "").strip()
    if not text:
        raise EmptyNoteError("Investigation note cannot be empty.")

    note_id = crud.add_fraud_case_note(case_id, investigator_username, text, db_path=db_path)
    # Keep the convenience "latest note" column in sync for list views.
    crud.update_fraud_case_status(case_id, case["status"], investigator_notes=text, db_path=db_path)
    return crud.get_fraud_case(case_id, db_path=db_path) | {"note_id": note_id}


def transition_status(
    case_id: int,
    new_status: str,
    investigator_username: str,
    note_text: Optional[str] = None,
    db_path: DbPath = None,
) -> dict:
    """Move a case to `new_status`, only if that is a legal transition from
    its current status. Always records an audit-trail note (Section 28)
    describing the transition, with any investigator commentary appended.

    Raises CaseNotFoundError / InvestigatorNotAuthorizedError /
    InvalidStatusTransitionError -- nothing is written on failure.
    """
    case = crud.get_fraud_case(case_id, db_path=db_path)
    if case is None:
        raise CaseNotFoundError(f"Fraud case #{case_id} does not exist.")
    _validate_investigator(investigator_username, db_path)

    if new_status not in CASE_STATUSES:
        raise ValueError(f"Unknown case status {new_status!r}. Must be one of {CASE_STATUSES}.")

    current_status = case["status"]
    legal_next = ALLOWED_TRANSITIONS.get(current_status, ())
    if new_status not in legal_next:
        if not legal_next:
            raise InvalidStatusTransitionError(
                f"Case #{case_id} is already '{current_status}', a terminal status. No further status changes are allowed."
            )
        raise InvalidStatusTransitionError(
            f"Cannot move case #{case_id} from '{current_status}' to '{new_status}'. "
            f"Allowed next status(es): {', '.join(legal_next)}."
        )

    audit_line = f"Status changed: {current_status} -> {new_status}"
    extra = (note_text or "").strip()
    if extra:
        audit_line += f" -- {extra}"

    crud.update_fraud_case_status(
        case_id, new_status, investigator_notes=audit_line, db_path=db_path
    )
    crud.add_fraud_case_note(case_id, investigator_username, audit_line, db_path=db_path)
    crud.add_audit_log(
        investigator_username, f"FRAUD_CASE_{new_status.upper().replace(' ', '_')}",
        "fraud_case", str(case_id), audit_line, db_path=db_path,
    )

    return crud.get_fraud_case(case_id, db_path=db_path)


def open_investigation(case_id: int, investigator_username: str, db_path: DbPath = None) -> dict:
    """Convenience wrapper: Pending -> Under Review, the first step an
    investigator takes on a new fraud case (Section 28)."""
    return transition_status(
        case_id, STATUS_UNDER_REVIEW, investigator_username,
        note_text="Investigation opened.", db_path=db_path,
    )


def confirm_fraud(case_id: int, investigator_username: str, note_text: str, db_path: DbPath = None) -> dict:
    """Under Review -> Confirmed Fraud. `note_text` (the investigator's
    reasoning) is required -- a confirmed-fraud decision without a
    documented reason isn't defensible for the case file."""
    if not (note_text or "").strip():
        raise EmptyNoteError("A reason must be documented when confirming fraud.")
    return transition_status(
        case_id, STATUS_CONFIRMED_FRAUD, investigator_username, note_text=note_text, db_path=db_path
    )


def mark_false_positive(case_id: int, investigator_username: str, note_text: str, db_path: DbPath = None) -> dict:
    """Under Review -> False Positive. Reason required, same rationale as
    confirm_fraud (Section 28).

    Doc item 4: if fraud_detector had automatically blocked the card over
    this case's transaction, a false-positive verdict automatically
    unblocks it again -- the customer shouldn't stay locked out of their
    card because of a prediction an investigator has now overturned."""
    if not (note_text or "").strip():
        raise EmptyNoteError("A reason must be documented when marking a case as a false positive.")
    result = transition_status(
        case_id, STATUS_FALSE_POSITIVE, investigator_username, note_text=note_text, db_path=db_path
    )
    transaction = crud.get_transaction(result["transaction_id"], db_path=db_path)
    if transaction is not None:
        card = crud.get_card(transaction["card_id"], db_path=db_path)
        if card is not None and card["status"] == "blocked":
            crud.update_card_status(transaction["card_id"], "active", db_path=db_path)
            crud.add_audit_log(
                investigator_username, "AUTO_UNBLOCK_CARD", "card", transaction["card_id"],
                f"Card automatically unblocked -- case #{case_id} resolved as a false positive",
                old_value="blocked", new_value="active", db_path=db_path,
            )
    return result


def compose_customer_alert_message(case_detail: "CaseDetail") -> str:
    """Build the alert text a customer would actually receive -- the SPECIFIC
    reasons the transaction was flagged (unusual amount, unfamiliar location,
    high velocity, etc. -- whatever fraud_detector.py's rule engine actually
    found), never a bare 'we detected fraud' with no explanation. Pulled
    straight from `fraud_cases.reasons`, the same human-readable list already
    shown to investigators -- there is exactly one explanation per case, not
    a separate customer-facing one that could drift out of sync."""
    case = case_detail.case
    txn = case_detail.transaction or {}
    amount = txn.get("amount")
    amount_text = f"NPR {amount:,.2f}" if isinstance(amount, (int, float)) else "an amount"
    merchant = txn.get("merchant", "a merchant")
    reasons = case.get("reasons") or []

    lines = [
        f"We flagged a {case['risk_level']} risk transaction of {amount_text} at {merchant} "
        f"(transaction {case['transaction_id']}) on your account.",
    ]
    if reasons:
        lines.append("Why this was flagged:")
        lines.extend(f"  - {reason}" for reason in reasons)
    else:
        lines.append("No specific rule reasons were recorded for this transaction.")
    lines.append(
        "If this was you, no action is needed. If you don't recognize this transaction, "
        "please contact us immediately."
    )
    return "\n".join(lines)


def notify_customer(case_id: int, investigator_username: str, db_path: DbPath = None) -> dict:
    """Send a fraud alert to the customer, WITH the specific reasons the
    transaction was flagged -- not just the model's probability number.

    This project has no real SMS/email gateway (see README "Known gaps"), so
    the "send" is simulated: the composed message is logged (so it's visible
    in logs/app.log for a demo) and permanently recorded as a case note, so
    there is a real, timestamped audit trail of exactly what the customer was
    told and when -- same as every other action on a case.
    """
    investigator = _validate_investigator(investigator_username, db_path)
    detail = get_case_detail(case_id, db_path=db_path)
    customer = detail.customer or {}
    message = compose_customer_alert_message(detail)

    channel = "email" if customer.get("email") else ("SMS" if customer.get("phone") else "no contact info on file")
    destination = customer.get("email") or customer.get("phone") or "unknown"

    logger.info(
        "SIMULATED customer alert (%s to %s) for case #%s:\n%s", channel, destination, case_id, message
    )

    note_text = f"[Customer Alert — simulated {channel} to {destination}]\n{message}"
    crud.add_fraud_case_note(case_id, investigator["username"], note_text, db_path=db_path)
    crud.add_audit_log(
        investigator["username"], "NOTIFY_CUSTOMER", "fraud_case", str(case_id),
        f"Simulated {channel} alert sent to {destination} for case #{case_id}",
        db_path=db_path,
    )
    return {"channel": channel, "destination": destination, "message": message}


def resolve_case(case_id: int, investigator_username: str, resolution_note: str, db_path: DbPath = None) -> dict:
    """Confirmed Fraud / False Positive -> Resolved (terminal). Requires a
    closing note (Section 28's "Resolution" field)."""
    if not (resolution_note or "").strip():
        raise EmptyNoteError("A resolution note is required to close a case.")
    return transition_status(
        case_id, STATUS_RESOLVED, investigator_username, note_text=resolution_note, db_path=db_path
    )


# ---------------------------------------------------------------------------
# Customer "Report Unauthorized Transaction" (doc item 7)
#
#     Transaction -> Customer sees it -> Customer reports it unauthorized
#         -> transaction.status = CUSTOMER_REPORTED, a fraud_case is opened
#         (source='CUSTOMER_REPORTED') -> appears in the admin Investigation
#         screen like any other case, entering the SAME Pending -> Under
#         Review -> Confirmed Fraud / False Positive -> Resolved workflow
#         above. A customer can only ever report THEIR OWN transaction
#         (enforced here, not just in the UI — Section 9/30).
# ---------------------------------------------------------------------------

def report_transaction_as_fraud(
    transaction_id: str,
    reporting_username: str,
    reason_text: str,
    db_path: DbPath = None,
) -> dict:
    """A customer reports one of their own transactions as unauthorized.
    Idempotent: reporting an already-reported/already-open case again just
    adds a note rather than opening a second case for the same transaction.

    Raises TransactionNotFoundError, ReportNotAuthorizedError, or
    EmptyNoteError -- nothing is written on failure.
    """
    text = (reason_text or "").strip()
    if not text:
        raise EmptyNoteError("A reason must be provided when reporting a transaction as unauthorized.")

    transaction = crud.get_transaction(transaction_id, db_path=db_path)
    if transaction is None:
        raise TransactionNotFoundError(f"Transaction '{transaction_id}' does not exist.")

    user = crud.get_user_by_username(reporting_username, db_path=db_path)
    if user is None or user["role"] != "customer" or user.get("customer_id") is None:
        raise ReportNotAuthorizedError(f"User '{reporting_username}' cannot report transactions.")
    if user["customer_id"] != transaction["customer_id"]:
        raise ReportNotAuthorizedError(
            "You can only report your own transactions."
        )

    note = f"Customer report: \"{text}\""

    existing = [
        c for c in crud.list_fraud_cases(customer_id=transaction["customer_id"], db_path=db_path)
        if c["transaction_id"] == transaction_id and c["status"] not in (STATUS_RESOLVED,)
    ]
    if existing:
        # Already has an open case (e.g. the model already flagged it) --
        # attach the customer's report as a note rather than opening a
        # duplicate case for the same transaction.
        case = existing[0]
        crud.add_fraud_case_note(case["case_id"], reporting_username, note, db_path=db_path)
        crud.update_transaction_status(transaction_id, "CUSTOMER_REPORTED", db_path=db_path)
        crud.add_audit_log(
            reporting_username, "CUSTOMER_REPORTED_TRANSACTION", "fraud_case",
            str(case["case_id"]), f"Added report to existing case for {transaction_id}", db_path=db_path,
        )
        return crud.get_fraud_case(case["case_id"], db_path=db_path)

    latest_prediction = crud.get_latest_prediction_for_transaction(transaction_id, db_path=db_path)
    case_id = crud.create_fraud_case(
        transaction_id=transaction_id,
        customer_id=transaction["customer_id"],
        fraud_probability=latest_prediction["fraud_probability"] if latest_prediction else 0.0,
        risk_level=latest_prediction["risk_level"] if latest_prediction else "MEDIUM",
        status=STATUS_PENDING,
        source="CUSTOMER_REPORTED",
        reasons=[note],
        model_prediction=latest_prediction["prediction"] if latest_prediction else None,
        db_path=db_path,
    )
    crud.add_fraud_case_note(case_id, reporting_username, note, db_path=db_path)
    crud.update_transaction_status(transaction_id, "CUSTOMER_REPORTED", db_path=db_path)
    crud.add_audit_log(
        reporting_username, "CUSTOMER_REPORTED_TRANSACTION", "fraud_case",
        str(case_id), f"Opened case for {transaction_id}: {text}", db_path=db_path,
    )
    return crud.get_fraud_case(case_id, db_path=db_path)
