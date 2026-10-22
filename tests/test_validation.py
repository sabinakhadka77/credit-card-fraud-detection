"""
tests/test_validation.py

Cross-validation, hyperparameter tuning, decision-threshold selection,
probability calibration, and persisted evaluation curves (Section 19 —
"real numbers only"). Uses overlapping synthetic data (tests/data_factories)
so scores are not trivially perfect.
"""

import json

import numpy as np
import pytest

from src.evaluation.metrics import build_curve_bundle, calibration_curve_data, compute_classification_metrics, downsample_curve
from src.evaluation.validation import (
    DEFAULT_THRESHOLD,
    cross_validate_model,
    out_of_fold_probabilities,
    select_threshold,
    tune_hyperparameters,
    usable_n_splits,
)
from src.models.calibration import CalibratedModel, ScoreCalibrator, choose_calibration_method
from src.models.predictor import predict_transaction
from src.models.trainer import TrainingOptions, train_single_model
from src.preprocessing.pipeline import prepare_dataset
from tests.data_factories import bank_df

pytestmark = [pytest.mark.ml, pytest.mark.evaluation]


@pytest.fixture(scope="module")
def prepared_smote():
    return prepare_dataset(bank_df(n=900, seed=3), imbalance_method="smote")


@pytest.fixture(scope="module")
def prepared_cw():
    return prepare_dataset(bank_df(n=900, seed=3), imbalance_method="class_weight")


# ---------------------------------------------------------------------------
class TestCrossValidation:
    def test_returns_mean_and_std_for_every_metric(self, prepared_smote):
        cv = cross_validate_model(prepared_smote, "logistic_regression", n_splits=4)
        assert cv is not None and cv.n_splits == 4
        assert set(cv.metrics) == {"precision", "recall", "f1", "roc_auc", "pr_auc"}
        for m in cv.metrics.values():
            assert 0.0 <= m["mean"] <= 1.0 and m["std"] >= 0.0

    def test_works_for_all_three_models_and_both_imbalance_methods(self, prepared_smote, prepared_cw):
        for prepared in (prepared_smote, prepared_cw):
            for key in ("logistic_regression", "decision_tree", "random_forest"):
                assert cross_validate_model(prepared, key, n_splits=3) is not None

    def test_smote_is_fitted_inside_folds_only(self, prepared_smote):
        """The validation frame must be the ORIGINAL (un-resampled) training
        rows — SMOTE's synthetic rows must never reach a validation fold."""
        assert len(prepared_smote.X_train_features) == len(prepared_smote.y_train_original)
        assert len(prepared_smote.y_train) > len(prepared_smote.y_train_original)  # resampled copy is bigger

    def test_too_few_frauds_is_skipped_not_crashed(self):
        # Two fraud rows in total; with a 50% split one lands in train and
        # one in test, so the TRAINING split has a single fraud case — too few
        # to fold. Cross-validation must be skipped gracefully, not crash.
        df = bank_df(n=200, fraud_ratio=0.0, seed=1)
        df.loc[[0, 1], "is_fraud"] = 1
        prepared = prepare_dataset(df, test_size=0.5, imbalance_method="class_weight")
        assert int(prepared.y_train_original.sum()) == 1
        assert usable_n_splits(prepared.y_train_original, 5) == 0
        assert cross_validate_model(prepared, "random_forest") is None
        assert out_of_fold_probabilities(prepared, "random_forest") is None

    def test_a_single_fraud_row_gives_a_clear_error_not_a_sklearn_traceback(self):
        df = bank_df(n=200, fraud_ratio=0.0, seed=1)
        df.loc[0, "is_fraud"] = 1
        with pytest.raises(ValueError, match="at least 2 fraud"):
            prepare_dataset(df, imbalance_method="class_weight")

    def test_n_splits_is_capped_by_minority_count(self):
        assert usable_n_splits(np.array([0] * 50 + [1] * 3), 5) == 3
        assert usable_n_splits(np.array([0] * 50 + [1] * 1), 5) == 0


class TestTuning:
    def test_returns_params_from_the_grid(self, prepared_cw):
        from src.models import decision_tree

        params, score = tune_hyperparameters(prepared_cw, "decision_tree", n_iter=4, n_splits=3)
        assert set(params) <= set(decision_tree.PARAM_GRID)
        for name, value in params.items():
            assert value in decision_tree.PARAM_GRID[name]
        assert 0.0 <= score <= 1.0


class TestOutOfFold:
    def test_every_training_row_gets_a_probability(self, prepared_smote):
        oof = out_of_fold_probabilities(prepared_smote, "random_forest", n_splits=3)
        assert len(oof) == len(prepared_smote.y_train_original)
        assert np.all((oof >= 0) & (oof <= 1))


# ---------------------------------------------------------------------------
class TestThresholdSelection:
    def test_beats_default_when_scores_sit_below_half(self):
        rng = np.random.default_rng(0)
        y = np.array([0] * 900 + [1] * 100)
        p = np.concatenate([rng.uniform(0.02, 0.18, 900), rng.uniform(0.15, 0.40, 100)])  # never reaches 0.5
        choice = select_threshold(y, p, "f1")
        f1_at_default = compute_classification_metrics(y, (p >= 0.5).astype(int), p).f1_score
        f1_at_choice = compute_classification_metrics(y, (p >= choice.threshold).astype(int), p).f1_score
        assert choice.threshold < DEFAULT_THRESHOLD
        assert f1_at_choice > f1_at_default
        assert f1_at_choice == pytest.approx(choice.score, abs=1e-9)

    def test_f2_prefers_recall_over_f1(self):
        rng = np.random.default_rng(1)
        y = np.array([0] * 900 + [1] * 100)
        p = np.concatenate([rng.beta(2, 8, 900), rng.beta(5, 4, 100)])
        f1c, f2c = select_threshold(y, p, "f1"), select_threshold(y, p, "f2")
        assert f2c.recall >= f1c.recall
        assert f2c.threshold <= f1c.threshold

    def test_single_class_falls_back_to_default(self):
        choice = select_threshold(np.zeros(20), np.linspace(0, 1, 20))
        assert choice.threshold == DEFAULT_THRESHOLD and choice.strategy == "default"

    def test_too_few_fraud_examples_keeps_the_default(self):
        # 3 fraud cases can't support a tuned cut-off — it would degenerate to ~0.
        y = np.array([0] * 97 + [1] * 3)
        p = np.concatenate([np.linspace(0.0, 0.2, 97), [0.05, 0.10, 0.30]])
        choice = select_threshold(y, p, "f1")
        assert choice.threshold == DEFAULT_THRESHOLD
        assert "too few" in choice.strategy

    def test_scores_with_no_signal_keep_the_default(self):
        # every score identical -> the only "optimum" is flag-everything, which is useless
        y = np.array([0] * 180 + [1] * 20)
        choice = select_threshold(y, np.full(200, 0.3), "f1")
        assert choice.threshold == DEFAULT_THRESHOLD
        assert "no usable signal" in choice.strategy

    def test_unknown_strategy_rejected(self):
        with pytest.raises(ValueError):
            select_threshold(np.array([0, 1]), np.array([0.1, 0.9]), "accuracy")


class TestCalibration:
    @staticmethod
    def _inflated_scores(n=6000, seed=0):
        """Scores that are systematically too high (what SMOTE/class_weight does)."""
        rng = np.random.default_rng(seed)
        true_p = rng.beta(0.6, 12, n)  # mean ~ 5%
        y = (rng.random(n) < true_p).astype(int)
        logit = np.log(true_p / (1 - true_p)) + 2.5
        return y, 1 / (1 + np.exp(-logit)), true_p

    @pytest.mark.parametrize("method", ["sigmoid", "isotonic"])
    def test_calibrator_removes_the_inflation(self, method):
        y, raw, _ = self._inflated_scores()
        cal = ScoreCalibrator(method).fit(raw[:4000], y[:4000])
        fixed = cal.predict(raw[4000:])
        y_test = y[4000:]
        assert abs(fixed.mean() - y_test.mean()) < abs(raw[4000:].mean() - y_test.mean()) / 3
        brier = lambda p: float(np.mean((p - y_test) ** 2))  # noqa: E731
        assert brier(fixed) < brier(raw[4000:])

    def test_calibrated_scores_stay_monotone_and_bounded(self):
        y, raw, _ = self._inflated_scores()
        cal = ScoreCalibrator("sigmoid").fit(raw, y)
        grid = np.linspace(0.001, 0.999, 200)
        out = cal.predict(grid)
        assert np.all(np.diff(out) >= -1e-12) and out.min() >= 0 and out.max() <= 1

    def test_needs_both_classes(self):
        with pytest.raises(ValueError):
            ScoreCalibrator().fit(np.array([0.1, 0.2]), np.array([0, 0]))

    def test_method_choice_depends_on_positive_count(self):
        assert choose_calibration_method(40) == "sigmoid"
        assert choose_calibration_method(1000) == "isotonic"

    def test_wrapper_delegates_attributes_and_pickles(self, prepared_cw):
        import pickle

        from src.models import random_forest

        model = random_forest.build_model(class_weight="balanced").fit(prepared_cw.X_train, prepared_cw.y_train)
        oof = out_of_fold_probabilities(prepared_cw, "random_forest", n_splits=3)
        wrapped = CalibratedModel(model, ScoreCalibrator("sigmoid").fit(oof, prepared_cw.y_train_original))
        assert hasattr(wrapped, "feature_importances_")          # forwarded to the forest
        restored = pickle.loads(pickle.dumps(wrapped))            # no recursion on unpickle
        assert np.allclose(restored.predict_proba(prepared_cw.X_test), wrapped.predict_proba(prepared_cw.X_test))
        assert wrapped.predict_proba(prepared_cw.X_test).shape[1] == 2


class TestCurves:
    def test_curve_bundle_is_real_and_bounded(self):
        rng = np.random.default_rng(0)
        y = (rng.random(5000) < 0.05).astype(int)
        p = np.clip(0.05 + 0.5 * y * rng.random(5000) + rng.normal(0, 0.05, 5000), 0, 1)
        b = build_curve_bundle(y, p, max_points=100)
        assert len(b["roc"]["fpr"]) <= 100 and len(b["pr"]["recall"]) <= 100
        assert b["roc"]["fpr"][0] == 0.0 and b["roc"]["fpr"][-1] == 1.0   # endpoints preserved
        assert 0.5 < b["roc"]["auc"] <= 1.0
        assert b["n_test"] == 5000 and b["n_test_fraud"] == int(y.sum())
        json.dumps(b)  # must be JSON-serialisable for the meta file

    def test_downsample_keeps_endpoints_and_short_curves_untouched(self):
        xs = list(np.linspace(0, 1, 1000))
        dx, dy = downsample_curve(xs, xs, 50)
        assert len(dx) <= 50 and dx[0] == 0 and dx[-1] == 1
        assert downsample_curve([0, 1], [0, 1], 50) == ([0.0, 1.0], [0.0, 1.0])

    def test_calibration_curve_handles_single_class(self):
        assert calibration_curve_data(np.zeros(10), np.linspace(0, 1, 10)) == {"prob_pred": [], "prob_true": []}

    def test_brier_score_is_reported(self):
        y = np.array([0, 0, 1, 1])
        m = compute_classification_metrics(y, y, np.array([0.0, 0.0, 1.0, 1.0]))
        assert m.brier_score == 0.0


# ---------------------------------------------------------------------------
class TestThoroughTraining:
    def test_thorough_mode_persists_everything(self, temp_db, isolated_models_dir):
        prepared = prepare_dataset(bank_df(n=900, seed=4), imbalance_method="smote")
        opts = TrainingOptions.thorough()
        opts.cv_folds = 3
        result = train_single_model("random_forest", prepared, "unit.csv", db_path=temp_db, options=opts)
        assert result.success, result.error

        meta = json.loads((isolated_models_dir / "random_forest_meta.json").read_text())
        assert meta["cross_validation"]["n_splits"] == 3
        assert meta["calibration"]["method"] in ("sigmoid", "isotonic")
        assert "brier_before" in meta["calibration"] and "brier_after" in meta["calibration"]
        assert 0.01 <= meta["threshold"] <= 0.99
        assert meta["threshold_selection"]["strategy"] == "f1"
        assert meta["curves"]["roc"]["fpr"] and meta["curves"]["pr"]["recall"]
        assert meta["metrics_at_default_threshold"] != meta["metrics"] or meta["threshold"] == 0.5
        assert meta["options"]["cross_validate"] is True

    def test_live_prediction_uses_the_stored_threshold(self, temp_db, isolated_models_dir):
        prepared = prepare_dataset(bank_df(n=900, seed=4), imbalance_method="class_weight")
        opts = TrainingOptions(optimise_threshold=True, cv_folds=3)
        result = train_single_model("logistic_regression", prepared, "unit.csv", db_path=temp_db, options=opts)
        assert result.success
        txn = {"amount": 60000.0, "transaction_time": "2026-02-03 02:10:00", "merchant_category": "Jewelry",
               "location": "Janakpur", "device": "Web Browser", "transaction_type": "Online"}
        out = predict_transaction("logistic_regression", txn)
        assert out["threshold"] == pytest.approx(result.threshold)
        assert out["prediction"] == int(out["fraud_probability"] >= result.threshold)

    def test_tuning_records_best_params(self, temp_db, isolated_models_dir):
        prepared = prepare_dataset(bank_df(n=700, seed=6), imbalance_method="class_weight")
        opts = TrainingOptions(tune=True, tune_iterations=3, cv_folds=3)
        result = train_single_model("decision_tree", prepared, "unit.csv", db_path=temp_db, options=opts)
        assert result.success and result.best_params
        meta = json.loads((isolated_models_dir / "decision_tree_meta.json").read_text())
        assert meta["best_params"] == result.best_params and 0 <= meta["tuning_cv_pr_auc"] <= 1

    def test_default_options_keep_the_fast_legacy_behaviour(self, temp_db, isolated_models_dir):
        prepared = prepare_dataset(bank_df(n=500, seed=7), imbalance_method="class_weight")
        result = train_single_model("decision_tree", prepared, "unit.csv", db_path=temp_db)
        assert result.success and result.threshold == DEFAULT_THRESHOLD
        assert result.cross_validation is None and result.calibration is None
        meta = json.loads((isolated_models_dir / "decision_tree_meta.json").read_text())
        assert meta["cross_validation"] is None and meta["calibration"] is None
        assert meta["curves"]["roc"]["fpr"]  # curves are persisted even in fast mode

    def test_thorough_on_tiny_fraud_count_degrades_gracefully(self, temp_db, isolated_models_dir):
        df = bank_df(n=300, fraud_ratio=0.0, seed=8)
        df.loc[:2, "is_fraud"] = 1
        prepared = prepare_dataset(df, imbalance_method="class_weight")
        result = train_single_model("decision_tree", prepared, "tiny.csv", db_path=temp_db, options=TrainingOptions.thorough())
        assert result.success and result.threshold == DEFAULT_THRESHOLD  # fell back, didn't crash
