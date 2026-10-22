"""
tests/test_external_validation.py

External validation = scoring an already-trained model on a dataset it never saw.
These tests pin the properties that make that result trustworthy: no re-fitting,
the model's own threshold, refusal of a wrong schema, and honest accounting of
rows that could not be scored.
"""

import numpy as np
import pandas as pd
import pytest

from config.settings import EXTERNAL_VALIDATION_DATASET_PATH, SYNTHETIC_ENGINEERED_DATASET_PATH
from src.evaluation.external_validation import (
    ExternalDatasetError,
    ExternalSchemaMismatchError,
    evaluate_loaded_model,
    evaluate_saved_model,
    evaluate_saved_runs,
)
from src.evaluation.saved_runs import load_saved_runs
from src.models.predictor import load_versioned_model
from src.models.trainer import TrainingOptions, train_single_model
from src.preprocessing.pipeline import detect_dataset_schema, prepare_dataset
from tests.data_factories import bank_df, engineered_df

pytestmark = [pytest.mark.ml, pytest.mark.evaluation]


@pytest.fixture
def trained(temp_db, isolated_models_dir):
    """A Random Forest trained (thorough mode, so it has a tuned threshold) on engineered_df(seed=0)."""
    prepared = prepare_dataset(engineered_df(n=1500, seed=0), imbalance_method="class_weight")
    options = TrainingOptions.thorough()
    options.cv_folds = 3
    result = train_single_model("random_forest", prepared, "train_a.csv", db_path=temp_db, options=options)
    assert result.success, result.error
    return result


def _external(**kw):
    return engineered_df(n=kw.pop("n", 1200), seed=kw.pop("seed", 99), **kw)


class TestScoring:
    def test_returns_real_metrics_on_unseen_data(self, trained):
        loaded = load_versioned_model("random_forest", trained.version)
        res = evaluate_loaded_model(loaded, _external(), "ext.csv", version=trained.version, trained_on="train_a.csv")
        m = res.metrics
        assert res.rows_evaluated == 1200 and res.tested_on == "ext.csv" and res.schema == "engineered_transactions"
        assert m.true_positives + m.false_positives + m.false_negatives + m.true_negatives == 1200
        assert 0.5 < m.roc_auc <= 1.0          # the factory data is learnable, so well above chance
        assert res.fraud_count == m.true_positives + m.false_negatives

    def test_matches_an_independent_recomputation(self, trained):
        """Re-derive the predictions by hand from the stored bundle and compare."""
        loaded = load_versioned_model("random_forest", trained.version)
        df = _external()
        res = evaluate_loaded_model(loaded, df, "ext.csv")

        from src.preprocessing.pipeline import engineer_for_schema, raw_feature_columns_for_schema
        feats = engineer_for_schema(df, "engineered_transactions")[raw_feature_columns_for_schema("engineered_transactions")]
        proba = loaded.model.predict_proba(loaded.preprocessor.transform(feats))[:, 1]
        predicted_positive = int((proba >= loaded.threshold).sum())
        assert res.metrics.true_positives + res.metrics.false_positives == predicted_positive

    def test_uses_the_models_own_threshold_and_reports_default_too(self, trained):
        loaded = load_versioned_model("random_forest", trained.version)
        assert loaded.threshold != 0.5            # thorough training tuned it; otherwise this test proves nothing
        df = _external()
        res = evaluate_loaded_model(loaded, df, "ext.csv")

        from src.preprocessing.pipeline import engineer_for_schema, raw_feature_columns_for_schema
        feats = engineer_for_schema(df, "engineered_transactions")[raw_feature_columns_for_schema("engineered_transactions")]
        proba = loaded.model.predict_proba(loaded.preprocessor.transform(feats))[:, 1]

        def alerts(m):
            return m.true_positives + m.false_positives

        assert res.threshold == loaded.threshold
        assert alerts(res.metrics) == int((proba >= loaded.threshold).sum())
        assert alerts(res.metrics_at_default_threshold) == int((proba >= 0.5).sum())

    def test_never_refits_the_preprocessor(self, trained):
        loaded = load_versioned_model("random_forest", trained.version)
        scaler = loaded.preprocessor.named_transformers_["num"]
        mean_before, scale_before = scaler.mean_.copy(), scaler.scale_.copy()
        # deliberately very different distribution: if anything were re-fitted the stats would move
        shifted = _external()
        shifted["Amount"] = shifted["Amount"] * 50
        evaluate_loaded_model(loaded, shifted, "shifted.csv")
        assert np.array_equal(scaler.mean_, mean_before) and np.array_equal(scaler.scale_, scale_before)

    def test_generalisation_gap_uses_training_metrics(self, trained):
        loaded = load_versioned_model("random_forest", trained.version)
        res = evaluate_loaded_model(loaded, _external(), "ext.csv", training_metrics=trained.metrics.as_dict())
        gap = res.generalisation_gap()
        assert set(gap) >= {"f1_score", "roc_auc", "pr_auc"}
        assert gap["roc_auc"] == pytest.approx(res.metrics.roc_auc - trained.metrics.roc_auc)
        assert evaluate_loaded_model(loaded, _external(), "ext.csv").generalisation_gap() == {}

    def test_single_class_external_file_does_not_crash(self, trained):
        loaded = load_versioned_model("random_forest", trained.version)
        df = _external()
        df["Is_Fraud"] = 0
        res = evaluate_loaded_model(loaded, df, "all_legit.csv")
        assert res.single_class and np.isnan(res.metrics.roc_auc)


class TestRefusalsAndHonestAccounting:
    def test_wrong_schema_is_refused_not_misscored(self, trained):
        loaded = load_versioned_model("random_forest", trained.version)
        with pytest.raises(ExternalSchemaMismatchError, match="bank_transactions"):
            evaluate_loaded_model(loaded, bank_df(), "bank.csv")

    def test_unrecognised_layout_is_refused(self, trained):
        loaded = load_versioned_model("random_forest", trained.version)
        with pytest.raises(ExternalSchemaMismatchError):
            evaluate_loaded_model(loaded, pd.DataFrame({"a": [1], "b": [2]}), "junk.csv")

    @pytest.mark.parametrize("bad", ["yes", 2, -1])
    def test_invalid_labels_rejected(self, trained, bad):
        loaded = load_versioned_model("random_forest", trained.version)
        df = _external()
        df["Is_Fraud"] = df["Is_Fraud"].astype(object)
        df.loc[0, "Is_Fraud"] = bad
        with pytest.raises(ExternalDatasetError, match="0 .*1"):
            evaluate_loaded_model(loaded, df, "bad_labels.csv")

    def test_missing_feature_column_gives_clear_error(self, trained):
        loaded = load_versioned_model("random_forest", trained.version)
        df = _external().drop(columns=["Device_Trust_Score"])
        with pytest.raises(ExternalDatasetError, match="Device_Trust_Score"):
            evaluate_loaded_model(loaded, df, "missing_col.csv")

    def test_rows_with_missing_values_are_dropped_and_counted(self, trained):
        loaded = load_versioned_model("random_forest", trained.version)
        df = _external()
        df.loc[[3, 10, 11], "Device_Trust_Score"] = np.nan
        res = evaluate_loaded_model(loaded, df, "nan.csv")
        assert res.rows_dropped_missing_values == 3
        assert res.rows_evaluated == res.rows_in_file - 3

    def test_duplicates_are_dropped_and_counted(self, trained):
        loaded = load_versioned_model("random_forest", trained.version)
        df = _external()
        df = pd.concat([df, df.iloc[:5]], ignore_index=True)
        res = evaluate_loaded_model(loaded, df, "dupes.csv")
        assert res.duplicates_dropped == 5 and res.rows_evaluated == 1200

    def test_unseen_categories_are_reported(self, trained):
        loaded = load_versioned_model("random_forest", trained.version)
        df = _external()
        df.loc[:20, "Merchant_Category"] = "casino"
        res = evaluate_loaded_model(loaded, df, "new_cat.csv")
        assert res.unseen_categories == {"Merchant_Category": ["casino"]}
        assert res.rows_evaluated == 1200        # still scored, just flagged

    def test_no_usable_rows_is_an_error(self, trained):
        loaded = load_versioned_model("random_forest", trained.version)
        df = _external(n=50)
        df["Amount"] = np.nan
        with pytest.raises(ExternalDatasetError, match="No usable rows"):
            evaluate_loaded_model(loaded, df, "all_nan.csv")


class TestSavedModelsAndFiles:
    def test_evaluate_saved_model_from_csv_file(self, trained, tmp_path):
        path = tmp_path / "ext.csv"
        _external().to_csv(path, index=False)
        res = evaluate_saved_model("random_forest", trained.version, path, trained_on="train_a.csv")
        assert res.version == trained.version and res.tested_on == "ext.csv" and res.trained_on == "train_a.csv"

    def test_evaluate_saved_runs_uses_latest_runs_and_training_metrics(self, trained, temp_db, tmp_path):
        path = tmp_path / "ext.csv"
        _external().to_csv(path, index=False)
        runs = load_saved_runs(db_path=temp_db)["train_a.csv"]
        results = evaluate_saved_runs(runs, path)
        assert [r.model_name for r in results] == ["random_forest"]
        assert results[0].training_metrics["roc_auc"] == pytest.approx(trained.metrics.roc_auc)
        assert results[0].as_dict()["generalisation_gap"]

    def test_evaluate_saved_runs_propagates_schema_mismatch(self, trained, temp_db, tmp_path):
        path = tmp_path / "bank.csv"
        bank_df().to_csv(path, index=False)
        with pytest.raises(ExternalSchemaMismatchError):
            evaluate_saved_runs(load_saved_runs(db_path=temp_db)["train_a.csv"], path)


class TestShippedExternalDataset:
    @pytest.mark.skipif(not EXTERNAL_VALIDATION_DATASET_PATH.exists(), reason="external dataset not generated")
    def test_dataset_is_valid_and_has_fraud(self):
        df = pd.read_csv(EXTERNAL_VALIDATION_DATASET_PATH)
        assert detect_dataset_schema(df) == "engineered_transactions"
        assert len(df) == 20_000 and 0.02 < df["Is_Fraud"].mean() < 0.06
        assert set(df["Is_Fraud"].unique()) == {0, 1}

    @pytest.mark.skipif(
        not (EXTERNAL_VALIDATION_DATASET_PATH.exists() and SYNTHETIC_ENGINEERED_DATASET_PATH.exists()),
        reason="datasets not present",
    )
    def test_dataset_does_not_overlap_the_training_file(self):
        """The whole point of an external set: no row the model could have memorised."""
        a = pd.read_csv(SYNTHETIC_ENGINEERED_DATASET_PATH)
        b = pd.read_csv(EXTERNAL_VALIDATION_DATASET_PATH)
        cols = [c for c in a.columns if c != "Transaction_ID"]
        assert len(a[cols].merge(b[cols], how="inner")) == 0
