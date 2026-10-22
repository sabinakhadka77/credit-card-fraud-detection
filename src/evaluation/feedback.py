"""
src/evaluation/feedback.py

Doc item 8 — the investigation-outcome feedback loop: once an investigator
resolves a fraud case as "Confirmed Fraud" or "False Positive", that is a
real-world verdict (`fraud_cases.actual_outcome`) that can be compared
against what the model originally predicted at the moment the case was
opened (`fraud_cases.model_prediction`, snapshotted by
fraud_detector.process_transaction()/investigation's reporting flow).

This is intentionally separate from src/evaluation/metrics.py, which
scores a model against a held-out TEST SET during training (Section 19).
This module instead scores the ACTIVE, deployed model against real
investigated outcomes accumulated during live use of the system — a
different, complementary signal ("is the model still doing well against
what investigators are actually finding?").

Only RESOLVED cases with a verdict are counted — Pending/Under Review
cases have no actual_outcome yet and are excluded rather than guessed.
"""

from __future__ import annotations

from dataclasses import dataclass

from src.database import crud

DbPath = object | None


@dataclass
class FeedbackSummary:
    total_investigated: int  # cases with a final verdict (Confirmed Fraud / False Positive)
    agreements: int          # model_prediction matched actual_outcome
    disagreements: int
    confirmed_fraud_count: int
    false_positive_count: int
    model_missed_fraud: int      # model said "not fraud" (0) but investigator confirmed fraud
    model_false_alarm: int       # model said "fraud" (1) but investigator marked false positive

    @property
    def agreement_rate(self) -> float:
        if self.total_investigated == 0:
            return 0.0
        return self.agreements / self.total_investigated


_OUTCOME_TO_PREDICTION = {"FRAUD": 1, "LEGITIMATE": 0}


def compute_feedback_summary(db_path: DbPath = None) -> FeedbackSummary:
    """Section 8/18: how often did the model's original prediction match
    what an investigator ultimately confirmed? Cases opened by a customer
    report with no prior ML alert (model_prediction is NULL) are excluded
    from the agreement count — there is nothing to compare — but still
    count toward confirmed_fraud/false_positive totals."""
    cases = crud.list_fraud_cases(db_path=db_path)

    total_investigated = 0
    agreements = 0
    disagreements = 0
    confirmed_fraud_count = 0
    false_positive_count = 0
    model_missed_fraud = 0
    model_false_alarm = 0

    for case in cases:
        outcome = case.get("actual_outcome")
        if outcome not in _OUTCOME_TO_PREDICTION:
            continue  # not yet resolved with a verdict

        total_investigated += 1
        if outcome == "FRAUD":
            confirmed_fraud_count += 1
        else:
            false_positive_count += 1

        model_pred = case.get("model_prediction")
        if model_pred is None:
            continue  # customer-reported case with no prior ML prediction to compare

        expected_pred = _OUTCOME_TO_PREDICTION[outcome]
        if model_pred == expected_pred:
            agreements += 1
        else:
            disagreements += 1
            if outcome == "FRAUD" and model_pred == 0:
                model_missed_fraud += 1
            elif outcome == "LEGITIMATE" and model_pred == 1:
                model_false_alarm += 1

    return FeedbackSummary(
        total_investigated=total_investigated,
        agreements=agreements,
        disagreements=disagreements,
        confirmed_fraud_count=confirmed_fraud_count,
        false_positive_count=false_positive_count,
        model_missed_fraud=model_missed_fraud,
        model_false_alarm=model_false_alarm,
    )
