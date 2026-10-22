"""
tests/test_models.py

Section 38: ML training, prediction, and model loading (including the
meta/artifact bundle from Section 17A). Uses a temp models directory and
temp DB so tests never touch the real models/ or database/ folders.
"""

import json

import joblib
import numpy as np
import pandas as pd
import pytest

from src.evaluation.metrics import compute_classification_metrics
from src.models import decision_tree, logistic_regression, random_forest
from src.models.trainer import train_models, train_single_model
from src.preprocessing.pipeline import prepare_dataset

pytestmark = pytest.mark.ml


def _bank_df(n=400, fraud_ratio=0.12, seed=0):
    rng = np.random.default_rng(seed)
    rows = []
    for i in range(n):
        is_fraud = 1 if rng.random() < fraud_ratio else 0
        if is_fraud:
            amount = rng.uniform(50000, 300000)
            hour = rng.choice([0, 1, 2, 3])
            device = "Web Browser"
            location = "Janakpur"
        else:
            amount = rng.uniform(100, 8000)
            hour = rng.integers(8, 21)
            device = "Mobile App"
            location = "Kathmandu"
        rows.append({
            "amount": amount,
            "transaction_time": f"2026-01-{(i % 28) + 1:02d} {hour:02d}:00:00",
            "merchant_category": rng.choice(["Grocery", "Electronics", "Travel"]),
            "location": location,
            "device": device,
            "transaction_type": rng.choice(["POS", "Online"]),
            "is_fraud": is_fraud,
        })
    return pd.DataFrame(rows)


@pytest.fixture
def isolated_models_dir(tmp_path, monkeypatch):
    """Redirect config.settings.model_path/model_meta_path (and their
    versioned counterparts) to a temp dir so tests never write into the
    real models/ folder."""
    import config.settings as settings

    def fake_model_path(key):
        return tmp_path / f"{key}.pkl"

    def fake_meta_path(key):
        return tmp_path / f"{key}_meta.json"

    def fake_versioned_path(key, version):
        return tmp_path / f"{key}_v{version}.pkl"

    def fake_versioned_meta_path(key, version):
        return tmp_path / f"{key}_v{version}_meta.json"

    monkeypatch.setattr(settings, "model_path", fake_model_path)
    monkeypatch.setattr(settings, "model_meta_path", fake_meta_path)
    monkeypatch.setattr(settings, "model_versioned_path", fake_versioned_path)
    monkeypatch.setattr(settings, "model_versioned_meta_path", fake_versioned_meta_path)
    # trainer.py imported these names directly, so patch its references too
    import src.models.trainer as trainer_module
    monkeypatch.setattr(trainer_module, "model_path", fake_model_path)
    monkeypatch.setattr(trainer_module, "model_meta_path", fake_meta_path)
    monkeypatch.setattr(trainer_module, "model_versioned_path", fake_versioned_path)
    monkeypatch.setattr(trainer_module, "model_versioned_meta_path", fake_versioned_meta_path)
    return tmp_path


class TestMetrics:
    def test_metrics_computed_from_real_predictions(self):
        y_true = np.array([0, 0, 0, 1, 1, 1, 1])
        y_pred = np.array([0, 0, 1, 1, 1, 0, 1])
        y_proba = np.array([0.1, 0.2, 0.6, 0.9, 0.8, 0.4, 0.95])
        m = compute_classification_metrics(y_true, y_pred, y_proba)
        assert 0.0 <= m.accuracy <= 1.0
        assert m.true_positives + m.false_negatives == 4  # total actual positives
        assert m.true_negatives + m.false_positives == 3  # total actual negatives

    def test_metrics_never_hardcoded_differ_between_datasets(self):
        y_true1 = np.array([0] * 8 + [1] * 2)
        y_pred1 = y_true1.copy()
        y_proba1 = y_true1.astype(float)
        m1 = compute_classification_metrics(y_true1, y_pred1, y_proba1)

        y_true2 = np.array([0] * 5 + [1] * 5)
        y_pred2 = np.array([0] * 3 + [1] * 7)
        y_proba2 = np.random.default_rng(1).random(10)
        m2 = compute_classification_metrics(y_true2, y_pred2, y_proba2)

        assert m1.as_dict() != m2.as_dict()  # genuinely computed, not fabricated constants


class TestModelFactories:
    def test_all_three_sklearn_models_buildable_and_fittable(self):
        X = np.random.default_rng(0).normal(size=(50, 4))
        y = np.array([0] * 40 + [1] * 10)
        for factory in (logistic_regression.build_model, decision_tree.build_model, random_forest.build_model):
            model = factory(class_weight="balanced", random_state=42, y_train=y)
            model.fit(X, y)
            proba = model.predict_proba(X)
            assert proba.shape == (50, 2)


class TestTrainer:
    def test_train_single_model_saves_bundle_and_meta_and_records_run(self, temp_db, isolated_models_dir):
        df = _bank_df(300, seed=2)
        prepared = prepare_dataset(df, imbalance_method="class_weight", random_state=42)

        result = train_single_model("random_forest", prepared, "unit_test_dataset.csv", db_path=temp_db)

        assert result.success
        assert result.metrics.accuracy >= 0
        assert (isolated_models_dir / "random_forest.pkl").exists()
        assert (isolated_models_dir / "random_forest_meta.json").exists()

        meta = json.loads((isolated_models_dir / "random_forest_meta.json").read_text())
        assert meta["schema"] == "bank_transactions"
        assert meta["num_features"] == len(prepared.feature_names)
        assert "metrics" in meta and "f1_score" in meta["metrics"]

        from src.database import crud
        runs = crud.list_training_runs(db_path=temp_db)
        assert len(runs) == 1
        assert runs[0]["model_name"] == "random_forest"

    def test_bundle_contains_model_preprocessor_and_feature_names_together(self, temp_db, isolated_models_dir):
        df = _bank_df(300, seed=3)
        prepared = prepare_dataset(df, imbalance_method="class_weight", random_state=42)
        train_single_model("decision_tree", prepared, "unit_test_dataset.csv", db_path=temp_db)

        bundle = joblib.load(isolated_models_dir / "decision_tree.pkl")
        assert set(bundle.keys()) >= {"model", "preprocessor", "feature_names", "schema"}
        assert bundle["schema"] == "bank_transactions"
        assert len(bundle["feature_names"]) == prepared.X_train.shape[1]

    def test_xgboost_was_removed_not_just_hidden(self, temp_db, isolated_models_dir):
        """Project scope is Logistic Regression / Decision Tree / Random Forest
        only. XGBoost must not be trainable, listed, or importable — removed
        from the implementation entirely, not merely absent from the UI."""
        import importlib

        from config.settings import IMPLEMENTED_MODELS
        from src.models.trainer import DISPLAY_NAMES, MODEL_FACTORIES

        assert "xgboost" not in IMPLEMENTED_MODELS
        assert "xgboost" not in MODEL_FACTORIES
        assert "xgboost" not in DISPLAY_NAMES
        assert set(MODEL_FACTORIES) == {"logistic_regression", "decision_tree", "random_forest"}

        with pytest.raises(ModuleNotFoundError):
            importlib.import_module("src.models.xgboost_model")

        df = _bank_df(200, seed=4)
        prepared = prepare_dataset(df, imbalance_method="class_weight", random_state=42)
        results = train_models(["random_forest", "xgboost"], prepared, "unit_test_dataset.csv", db_path=temp_db)

        rf_result = next(r for r in results if r.model_name == "random_forest")
        xgb_result = next(r for r in results if r.model_name == "xgboost")
        assert rf_result.success is True
        assert xgb_result.success is False
        assert "unknown model" in xgb_result.error.lower()

    def test_unknown_model_key_returns_clear_error(self, temp_db, isolated_models_dir):
        df = _bank_df(100, seed=5)
        prepared = prepare_dataset(df, imbalance_method="class_weight", random_state=42)
        result = train_single_model("not_a_real_model", prepared, "unit_test_dataset.csv", db_path=temp_db)
        assert not result.success
        assert "Unknown model" in result.error


class TestPredictor:
    @pytest.fixture
    def trained_bundle(self, temp_db, isolated_models_dir, monkeypatch):
        import src.models.predictor as predictor_module
        monkeypatch.setattr(predictor_module, "model_path", lambda key: isolated_models_dir / f"{key}.pkl")
        predictor_module.clear_model_cache()

        df = _bank_df(300, seed=6)
        prepared = prepare_dataset(df, imbalance_method="class_weight", random_state=42)
        train_single_model("random_forest", prepared, "unit_test_dataset.csv", db_path=temp_db)
        return predictor_module

    def test_predict_transaction_returns_probability_and_prediction(self, trained_bundle):
        result = trained_bundle.predict_transaction("random_forest", {
            "amount": 250000, "transaction_time": "2026-01-01 02:00:00",
            "merchant_category": "Electronics", "location": "Janakpur",
            "device": "Web Browser", "transaction_type": "Online",
        })
        assert result["model_name"] == "random_forest"
        assert 0.0 <= result["fraud_probability"] <= 1.0
        assert result["prediction"] in (0, 1)

    def test_predict_transaction_missing_model_raises_clear_error(self, trained_bundle):
        with pytest.raises(trained_bundle.ModelNotFoundError):
            trained_bundle.predict_transaction("no_such_model", {
                "amount": 100, "transaction_time": "2026-01-01 10:00:00",
                "merchant_category": "Grocery", "location": "Kathmandu",
                "device": "POS Terminal", "transaction_type": "POS",
            })

    def test_schema_mismatch_rejected_for_live_inference(self, trained_bundle, isolated_models_dir):
        bundle = joblib.load(isolated_models_dir / "random_forest.pkl")
        bad_bundle = dict(bundle)
        bad_bundle["schema"] = "creditcard"
        joblib.dump(bad_bundle, isolated_models_dir / "bad_schema.pkl")

        with pytest.raises(trained_bundle.UnsupportedModelSchemaError):
            trained_bundle.predict_transaction("bad_schema", {
                "amount": 100, "transaction_time": "2026-01-01 10:00:00",
                "merchant_category": "Grocery", "location": "Kathmandu",
                "device": "POS Terminal", "transaction_type": "POS",
            })

    def test_feature_mismatch_rejected_rather_than_silently_mispredicting(self, trained_bundle, isolated_models_dir):
        bundle = joblib.load(isolated_models_dir / "random_forest.pkl")
        bad_bundle = dict(bundle)
        bad_bundle["feature_names"] = bundle["feature_names"][:5]
        joblib.dump(bad_bundle, isolated_models_dir / "bad_features.pkl")

        with pytest.raises(trained_bundle.FeatureMismatchError):
            trained_bundle.predict_transaction("bad_features", {
                "amount": 100, "transaction_time": "2026-01-01 10:00:00",
                "merchant_category": "Grocery", "location": "Kathmandu",
                "device": "POS Terminal", "transaction_type": "POS",
            })
