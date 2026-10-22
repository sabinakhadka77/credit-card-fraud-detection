"""
src/models/decision_tree.py

Interpretable tree-based classification model (Section 17).
"""

from __future__ import annotations

from sklearn.tree import DecisionTreeClassifier

MODEL_NAME = "decision_tree"
DISPLAY_NAME = "Decision Tree"

PARAM_GRID = {
    "max_depth": [4, 6, 8, 10, 14],
    "min_samples_leaf": [1, 5, 10, 20],
    "criterion": ["gini", "entropy"],
}


def build_model(
    class_weight: str | None = "balanced",
    max_depth: int | None = 10,
    min_samples_leaf: int = 5,
    criterion: str = "gini",
    random_state: int = 42,
    y_train=None,  # unused; present for a uniform build_model(...) call signature across all models
    **kwargs,
) -> DecisionTreeClassifier:
    return DecisionTreeClassifier(
        max_depth=max_depth,
        min_samples_leaf=min_samples_leaf,
        criterion=criterion,
        class_weight=class_weight,
        random_state=random_state,
    )
