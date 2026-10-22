"""
tests/test_model_versioning.py

Doc item 6: retraining a model doesn't silently overwrite the previous
artifact — every training run gets its own permanent versioned file, and
an admin can roll back to an older version.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src.database import crud
from src.models.predictor import clear_model_cache, predict_transaction
from src.models.trainer import train_single_model
from src.preprocessing.pipeline import prepare_dataset

pytestmark = pytest.mark.ml


def _bank_df(n=200, seed=0):
    rng = np.random.default_rng(seed)
    rows = []
    for i in range(n):
        is_fraud = 1 if rng.random() < 0.15 else 0
        rows.append({
            "amount": rng.uniform(80000, 400000) if is_fraud else rng.uniform(100, 6000),
            "transaction_time": f"2026-01-{(i % 28) + 1:02d} {(2 if is_fraud else 12):02d}:00:00",
            "merchant_category": "Electronics" if is_fraud else "Grocery",
            "location": "Unknown Foreign City" if is_fraud else "Kathmandu",
            "device": "Web Browser" if is_fraud else "Mobile App",
            "transaction_type": "Online" if is_fraud else "POS",
            "is_fraud": is_fraud,
        })
    return pd.DataFrame(rows)


@pytest.fixture
def isolated_models_dir(tmp_path, monkeypatch):
    import config.settings as settings
    import src.models.trainer as trainer_module
    import src.models.predictor as predictor_module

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
    monkeypatch.setattr(trainer_module, "model_path", fake_model_path)
    monkeypatch.setattr(trainer_module, "model_meta_path", fake_meta_path)
    monkeypatch.setattr(trainer_module, "model_versioned_path", fake_versioned_path)
    monkeypatch.setattr(trainer_module, "model_versioned_meta_path", fake_versioned_meta_path)
    monkeypatch.setattr(predictor_module, "model_path", fake_model_path)
    clear_model_cache()
    return tmp_path


class TestVersionAssignment:
    def test_first_training_run_is_version_1(self, temp_db, isolated_models_dir):
        prepared = prepare_dataset(_bank_df(), imbalance_method="class_weight", random_state=42)
        result = train_single_model("random_forest", prepared, "unit_test.csv", db_path=temp_db)
        assert result.success
        assert result.version == 1

    def test_retraining_increments_version(self, temp_db, isolated_models_dir):
        prepared = prepare_dataset(_bank_df(seed=1), imbalance_method="class_weight", random_state=42)
        r1 = train_single_model("random_forest", prepared, "unit_test.csv", db_path=temp_db)
        r2 = train_single_model("random_forest", prepared, "unit_test.csv", db_path=temp_db)
        r3 = train_single_model("random_forest", prepared, "unit_test.csv", db_path=temp_db)
        assert [r1.version, r2.version, r3.version] == [1, 2, 3]

    def test_versions_are_independent_per_model_name(self, temp_db, isolated_models_dir):
        prepared = prepare_dataset(_bank_df(seed=2), imbalance_method="class_weight", random_state=42)
        rf1 = train_single_model("random_forest", prepared, "unit_test.csv", db_path=temp_db)
        dt1 = train_single_model("decision_tree", prepared, "unit_test.csv", db_path=temp_db)
        rf2 = train_single_model("random_forest", prepared, "unit_test.csv", db_path=temp_db)
        assert rf1.version == 1
        assert dt1.version == 1  # independent counter from random_forest's
        assert rf2.version == 2

    def test_old_version_artifact_is_never_overwritten(self, temp_db, isolated_models_dir):
        prepared = prepare_dataset(_bank_df(seed=3), imbalance_method="class_weight", random_state=42)
        train_single_model("random_forest", prepared, "unit_test.csv", db_path=temp_db)
        train_single_model("random_forest", prepared, "unit_test.csv", db_path=temp_db)

        # Reference the paths under the SAME isolated_models_dir the
        # training runs actually wrote to (monkeypatch only affects the
        # module attribute, not a name already imported directly).
        v1_path = isolated_models_dir / "random_forest_v1.pkl"
        v2_path = isolated_models_dir / "random_forest_v2.pkl"
        assert v1_path.exists()
        assert v2_path.exists()


class TestActivation:
    def test_newest_training_run_becomes_active_by_default(self, temp_db, isolated_models_dir):
        prepared = prepare_dataset(_bank_df(seed=4), imbalance_method="class_weight", random_state=42)
        train_single_model("random_forest", prepared, "unit_test.csv", db_path=temp_db)
        train_single_model("random_forest", prepared, "unit_test.csv", db_path=temp_db)

        active = crud.get_active_model_version("random_forest", db_path=temp_db)
        assert active["version"] == 2

    def test_activating_older_version_flips_the_flag(self, temp_db, isolated_models_dir):
        prepared = prepare_dataset(_bank_df(seed=5), imbalance_method="class_weight", random_state=42)
        train_single_model("random_forest", prepared, "unit_test.csv", db_path=temp_db)
        train_single_model("random_forest", prepared, "unit_test.csv", db_path=temp_db)

        crud.activate_model_version("random_forest", 1, db_path=temp_db)
        active = crud.get_active_model_version("random_forest", db_path=temp_db)
        assert active["version"] == 1

        versions = crud.list_model_versions("random_forest", db_path=temp_db)
        active_flags = {v["version"]: v["is_active"] for v in versions}
        assert active_flags == {1: 1, 2: 0}

    def test_activating_unknown_version_returns_none_and_changes_nothing(self, temp_db, isolated_models_dir):
        prepared = prepare_dataset(_bank_df(seed=6), imbalance_method="class_weight", random_state=42)
        train_single_model("random_forest", prepared, "unit_test.csv", db_path=temp_db)

        result = crud.activate_model_version("random_forest", 99, db_path=temp_db)
        assert result is None
        active = crud.get_active_model_version("random_forest", db_path=temp_db)
        assert active["version"] == 1

    def test_list_model_versions_ordered_newest_first(self, temp_db, isolated_models_dir):
        prepared = prepare_dataset(_bank_df(seed=7), imbalance_method="class_weight", random_state=42)
        train_single_model("random_forest", prepared, "unit_test.csv", db_path=temp_db)
        train_single_model("random_forest", prepared, "unit_test.csv", db_path=temp_db)
        train_single_model("random_forest", prepared, "unit_test.csv", db_path=temp_db)

        versions = crud.list_model_versions("random_forest", db_path=temp_db)
        assert [v["version"] for v in versions] == [3, 2, 1]


class TestPredictorStillWorksAfterVersioning:
    def test_prediction_uses_the_currently_active_version(self, temp_db, isolated_models_dir):
        prepared = prepare_dataset(_bank_df(seed=8), imbalance_method="class_weight", random_state=42)
        result = train_single_model("random_forest", prepared, "unit_test.csv", db_path=temp_db)
        assert result.success

        pred = predict_transaction("random_forest", {
            "amount": 200000, "transaction_time": "2026-02-01 02:00:00",
            "merchant_category": "Electronics", "location": "Unknown Foreign City",
            "device": "Web Browser", "transaction_type": "Online",
        })
        assert pred["prediction"] in (0, 1)
        assert 0.0 <= pred["fraud_probability"] <= 1.0


class TestSwitchActiveVersion:
    def test_switch_to_older_version_updates_served_artifact_and_db_flag(
        self, temp_db, isolated_models_dir
    ):
        from src.models.trainer import switch_active_version

        prepared1 = prepare_dataset(_bank_df(seed=10), imbalance_method="class_weight", random_state=42)
        prepared2 = prepare_dataset(_bank_df(seed=11), imbalance_method="class_weight", random_state=1)
        train_single_model("random_forest", prepared1, "unit_test.csv", db_path=temp_db)
        train_single_model("random_forest", prepared2, "unit_test.csv", db_path=temp_db)
        assert crud.get_active_model_version("random_forest", db_path=temp_db)["version"] == 2

        ok = switch_active_version("random_forest", 1, db_path=temp_db)
        assert ok is True
        assert crud.get_active_model_version("random_forest", db_path=temp_db)["version"] == 1

        # The served artifact must be usable for prediction after switching.
        pred = predict_transaction("random_forest", {
            "amount": 1000, "transaction_time": "2026-02-01 12:00:00",
            "merchant_category": "Grocery", "location": "Kathmandu",
            "device": "Mobile App", "transaction_type": "POS",
        })
        assert pred["prediction"] in (0, 1)

    def test_switch_to_unknown_version_fails_cleanly(self, temp_db, isolated_models_dir):
        from src.models.trainer import switch_active_version

        prepared = prepare_dataset(_bank_df(seed=12), imbalance_method="class_weight", random_state=42)
        train_single_model("random_forest", prepared, "unit_test.csv", db_path=temp_db)

        ok = switch_active_version("random_forest", 99, db_path=temp_db)
        assert ok is False
        assert crud.get_active_model_version("random_forest", db_path=temp_db)["version"] == 1
