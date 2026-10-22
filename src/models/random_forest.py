"""
src/models/random_forest.py

Ensemble tree-based classifier (Section 17). Defaulted as the initial
active model (config.settings.DEFAULT_ACTIVE_MODEL) since ensembles
typically give the strongest baseline recall/precision trade-off on
imbalanced fraud data without extra tuning.
"""

from __future__ import annotations

from sklearn.ensemble import RandomForestClassifier

MODEL_NAME = "random_forest"
DISPLAY_NAME = "Random Forest"

# Search space used by hyperparameter tuning (src/evaluation/validation.py).
# Deliberately small: this is a semester-project machine, not a cluster.
PARAM_GRID = {
    "n_estimators": [100, 200, 300],
    "max_depth": [6, 10, 14, None],
    "min_samples_leaf": [1, 3, 5, 10],
    "max_features": ["sqrt", 0.5],
}


def build_model(
    class_weight: str | None = "balanced",
    n_estimators: int = 200,
    max_depth: int | None = 12,
    min_samples_leaf: int = 3,
    max_features: str | float = "sqrt",
    random_state: int = 42,
    y_train=None,  # unused; present for a uniform build_model(...) call signature across all models
    **kwargs,
) -> RandomForestClassifier:
    return RandomForestClassifier(
        n_estimators=n_estimators,
        max_depth=max_depth,
        min_samples_leaf=min_samples_leaf,
        max_features=max_features,
        class_weight=class_weight,
        random_state=random_state,
        n_jobs=-1,
    )
