"""
tests/test_model_schema_isolation.py

Regression tests for two model-artifact problems:

1. Training a model on a PUBLIC evaluation dataset (creditcard /
   engineered_transactions) used to overwrite the fixed "active" model file,
   so live fraud detection then failed with UnsupportedModelSchemaError until
   the demo dataset was retrained. Evaluation-only models must now be stored
   as versioned artifacts and never replace the live model.

2. A corrupted or swapped model file must be refused (checksum), not loaded.
"""

import json

import pytest

from src.database import crud
from src.models.predictor import ModelIntegrityError, clear_model_cache, load_model, predict_transaction
from src.models.trainer import LIVE_SCHEMA, switch_active_version, train_single_model
from src.preprocessing.pipeline import prepare_dataset
from tests.data_factories import bank_df, engineered_df

pytestmark = [pytest.mark.ml, pytest.mark.integrity]

_TXN = {
    "amount": 4200.0, "transaction_time": "2026-02-03 14:05:00", "merchant_category": "Grocery",
    "location": "Kathmandu", "device": "Mobile App", "transaction_type": "POS",
}


@pytest.fixture
def live_trained(temp_db, isolated_models_dir):
    prepared = prepare_dataset(bank_df(), imbalance_method="class_weight")
    result = train_single_model("random_forest", prepared, "demo_transactions.csv", db_path=temp_db)
    assert result.success and result.serves_live
    return result


class TestEvaluationDatasetsNeverReplaceLiveModel:
    def test_public_schema_training_leaves_live_model_untouched(self, temp_db, isolated_models_dir, live_trained):
        before = predict_transaction("random_forest", _TXN)["fraud_probability"]
        active_before = crud.get_active_model_version("random_forest", db_path=temp_db)

        prepared_eval = prepare_dataset(engineered_df(), imbalance_method="class_weight")
        assert prepared_eval.schema == "engineered_transactions"
        result = train_single_model("random_forest", prepared_eval, "engineered.csv", db_path=temp_db)
        assert result.success and not result.serves_live
        clear_model_cache()

        # live prediction still works and is byte-for-byte the same model
        after = predict_transaction("random_forest", _TXN)["fraud_probability"]
        assert after == before
        assert load_model("random_forest").schema == LIVE_SCHEMA
        assert crud.get_active_model_version("random_forest", db_path=temp_db)["version"] == active_before["version"]

    def test_evaluation_run_is_still_recorded_and_versioned(self, temp_db, isolated_models_dir, live_trained):
        prepared_eval = prepare_dataset(engineered_df(), imbalance_method="class_weight")
        result = train_single_model("random_forest", prepared_eval, "engineered.csv", db_path=temp_db)

        assert (isolated_models_dir / f"random_forest_v{result.version}.pkl").exists()
        meta = json.loads((isolated_models_dir / f"random_forest_v{result.version}_meta.json").read_text())
        assert meta["schema"] == "engineered_transactions" and meta["serves_live_predictions"] is False
        runs = crud.list_model_versions("random_forest", db_path=temp_db)
        assert {r["schema_name"] for r in runs} == {"bank_transactions", "engineered_transactions"}

    def test_active_meta_still_describes_the_live_schema(self, temp_db, isolated_models_dir, live_trained):
        train_single_model(
            "random_forest", prepare_dataset(engineered_df(), imbalance_method="class_weight"),
            "engineered.csv", db_path=temp_db,
        )
        active_meta = json.loads((isolated_models_dir / "random_forest_meta.json").read_text())
        assert active_meta["schema"] == LIVE_SCHEMA  # what Settings reads to list usable models

    def test_cannot_roll_back_to_an_evaluation_only_version(self, temp_db, isolated_models_dir, live_trained):
        eval_result = train_single_model(
            "random_forest", prepare_dataset(engineered_df(), imbalance_method="class_weight"),
            "engineered.csv", db_path=temp_db,
        )
        assert switch_active_version("random_forest", eval_result.version, db_path=temp_db) is False
        assert load_model("random_forest").schema == LIVE_SCHEMA

    def test_live_only_version_listing_hides_evaluation_versions(self, temp_db, isolated_models_dir, live_trained):
        train_single_model(
            "random_forest", prepare_dataset(engineered_df(), imbalance_method="class_weight"),
            "engineered.csv", db_path=temp_db,
        )
        live_versions = crud.list_model_versions("random_forest", db_path=temp_db, live_only=True)
        assert [v["schema_name"] for v in live_versions] == ["bank_transactions"]

    def test_can_still_roll_back_between_live_versions(self, temp_db, isolated_models_dir, live_trained):
        second = train_single_model(
            "random_forest", prepare_dataset(bank_df(seed=5), imbalance_method="class_weight"),
            "demo_v2.csv", db_path=temp_db,
        )
        assert switch_active_version("random_forest", live_trained.version, db_path=temp_db) is True
        assert crud.get_active_model_version("random_forest", db_path=temp_db)["version"] == live_trained.version
        assert second.version != live_trained.version


class TestModelIntegrity:
    def test_meta_records_checksum_and_intact_model_loads(self, live_trained, isolated_models_dir):
        meta = json.loads((isolated_models_dir / "random_forest_meta.json").read_text())
        assert len(meta["sha256"]) == 64
        assert predict_transaction("random_forest", _TXN)["prediction"] in (0, 1)

    def test_corrupted_model_file_is_refused(self, live_trained, isolated_models_dir):
        path = isolated_models_dir / "random_forest.pkl"
        path.write_bytes(path.read_bytes() + b"tampered")
        clear_model_cache()
        with pytest.raises(ModelIntegrityError):
            predict_transaction("random_forest", _TXN)

    def test_swapped_model_file_is_refused(self, temp_db, live_trained, isolated_models_dir):
        other = train_single_model(
            "decision_tree", prepare_dataset(bank_df(seed=9), imbalance_method="class_weight"),
            "other.csv", db_path=temp_db,
        )
        (isolated_models_dir / "random_forest.pkl").write_bytes((isolated_models_dir / "decision_tree.pkl").read_bytes())
        clear_model_cache()
        assert other.success
        with pytest.raises(ModelIntegrityError):
            load_model("random_forest", use_cache=False)

    def test_legacy_model_without_checksum_still_loads(self, live_trained, isolated_models_dir):
        meta_path = isolated_models_dir / "random_forest_meta.json"
        meta = json.loads(meta_path.read_text())
        meta.pop("sha256")
        meta_path.write_text(json.dumps(meta))
        clear_model_cache()
        assert load_model("random_forest", use_cache=False).schema == LIVE_SCHEMA

    def test_engine_reports_integrity_failure_as_detection_error(self, temp_db, live_trained, isolated_models_dir):
        from src.detection import fraud_detector as fd

        crud.create_customer("C1", "Test Customer", db_path=temp_db)
        crud.create_card("K1", "C1", "1234", "Visa", "2024-01-01", "2029-01-01", db_path=temp_db)
        path = isolated_models_dir / "random_forest.pkl"
        path.write_bytes(path.read_bytes() + b"x")
        clear_model_cache()
        with pytest.raises(fd.FraudDetectionError, match="integrity"):
            fd.process_transaction("C1", "K1", 1000, "2026-02-03 12:00:00", db_path=temp_db, model_key="random_forest")
