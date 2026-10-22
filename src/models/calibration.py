"""
src/models/calibration.py

Probability calibration for the fraud models.

Why it matters here: SMOTE oversampling and class_weight='balanced' both
teach a model a fraud rate far higher than reality, so its raw
predict_proba() values are inflated (a "0.8" does NOT mean "80% of such
transactions are fraud"). The application then feeds those numbers into
fixed risk bands (LOW < 30% < MEDIUM < 70% < HIGH < 90% < CRITICAL) and
shows them to the user as "% fraud probability" — which is only honest if
the probabilities are calibrated. Tree ensembles are also known to be
over/under-confident.

CalibratedModel wraps any fitted classifier plus a small calibrator that
was fitted on held-out, NON-resampled scores (out-of-fold predictions from
cross-validation on the real class distribution), and exposes the same
predict_proba()/predict() interface, so nothing downstream needs to know.

Implemented by hand rather than with sklearn's CalibratedClassifierCV
because that API changed between scikit-learn 1.3 and 1.8 (`cv="prefit"`
was deprecated and removed), and this project pins scikit-learn>=1.3,<2.
"""

from __future__ import annotations

from typing import Optional

import numpy as np
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression

_EPS = 1e-6


def _logit(p: np.ndarray) -> np.ndarray:
    p = np.clip(np.asarray(p, dtype=float), _EPS, 1 - _EPS)
    return np.log(p / (1 - p)).reshape(-1, 1)


class ScoreCalibrator:
    """Maps a raw fraud score in [0, 1] to a calibrated probability.

    method="sigmoid"  -> Platt scaling (logistic regression on the logit of
                         the score): smooth, needs few positives — the safe
                         default for small fraud counts.
    method="isotonic" -> monotone step function: more flexible but overfits
                         unless there are plenty of positives.
    """

    def __init__(self, method: str = "sigmoid"):
        if method not in ("sigmoid", "isotonic"):
            raise ValueError(f"Unknown calibration method {method!r}.")
        self.method = method
        self._model: Optional[object] = None

    def fit(self, scores: np.ndarray, y_true: np.ndarray) -> "ScoreCalibrator":
        scores = np.asarray(scores, dtype=float)
        y_true = np.asarray(y_true).astype(int)
        if len(np.unique(y_true)) < 2:
            raise ValueError("Calibration needs both classes present in the calibration data.")
        if self.method == "sigmoid":
            self._model = LogisticRegression(C=1e6, max_iter=1000).fit(_logit(scores), y_true)
        else:
            self._model = IsotonicRegression(y_min=0.0, y_max=1.0, out_of_bounds="clip").fit(scores, y_true)
        return self

    def predict(self, scores: np.ndarray) -> np.ndarray:
        scores = np.asarray(scores, dtype=float)
        if self._model is None:
            raise RuntimeError("ScoreCalibrator has not been fitted.")
        if self.method == "sigmoid":
            return self._model.predict_proba(_logit(scores))[:, 1]
        return np.clip(self._model.predict(scores), 0.0, 1.0)


def choose_calibration_method(n_positives: int) -> str:
    """Isotonic regression is only trustworthy with a decent number of
    positive examples; below that, Platt scaling is the safer choice."""
    return "isotonic" if n_positives >= 300 else "sigmoid"


class CalibratedModel:
    """A fitted classifier + a fitted ScoreCalibrator, behaving like one
    classifier. Unknown attributes (feature_importances_, coef_, ...) are
    forwarded to the wrapped model so feature-importance charts keep working."""

    classes_ = np.array([0, 1])

    def __init__(self, base_model, calibrator: ScoreCalibrator):
        self.base_model = base_model
        self.calibrator = calibrator

    def predict_proba(self, X) -> np.ndarray:
        raw = self.base_model.predict_proba(X)[:, 1]
        p = self.calibrator.predict(raw)
        return np.column_stack([1.0 - p, p])

    def predict(self, X, threshold: float = 0.5) -> np.ndarray:
        return (self.predict_proba(X)[:, 1] >= threshold).astype(int)

    def __getattr__(self, name: str):
        # Called only when normal lookup fails. Guard against recursion while
        # unpickling (base_model isn't set yet) and dunder probing.
        if name in ("base_model", "calibrator") or name.startswith("__"):
            raise AttributeError(name)
        return getattr(self.base_model, name)
