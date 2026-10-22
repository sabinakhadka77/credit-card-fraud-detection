"""
src/models/logistic_regression.py

Baseline linear classification model (Section 17).
"""

from __future__ import annotations

from sklearn.linear_model import LogisticRegression

MODEL_NAME = "logistic_regression"
DISPLAY_NAME = "Logistic Regression"

PARAM_GRID = {"C": [0.01, 0.1, 1.0, 10.0, 100.0]}


def build_model(
    class_weight: str | None = "balanced",
    C: float = 1.0,
    random_state: int = 42,
    y_train=None,  # unused; present for a uniform build_model(...) call signature across all models
    **kwargs,
) -> LogisticRegression:
    """`class_weight='balanced'` is used when imbalance handling is set to
    class_weight rather than SMOTE (Section 16) — pass None when SMOTE has
    already balanced the training data, to avoid double-correcting."""
    return LogisticRegression(
        C=C,
        max_iter=2000,
        class_weight=class_weight,
        random_state=random_state,
    )
