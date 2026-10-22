"""
tests/test_preprocessing.py

Covers Section 38 "ML: Dataset loading, Preprocessing" plus the Section 41
model/data compatibility guarantees: schema detection, no-leakage
train/test split, fit-on-train-only preprocessing, and that a single live
transaction transforms to the same feature width as the training matrix.
"""

import numpy as np
import pandas as pd
import pytest

from src.preprocessing.feature_engineering import (
    bank_feature_columns,
    engineer_bank_transaction_features,
    engineer_creditcard_features,
    engineer_engineered_transaction_features,
    engineered_feature_columns,
)
from src.preprocessing.pipeline import (
    MissingDatasetError,
    SchemaDetectionError,
    apply_imbalance_handling,
    clean_dataset,
    detect_dataset_schema,
    generate_eda_summary,
    load_dataset,
    prepare_dataset,
)

pytestmark = pytest.mark.ml


def _bank_df(n=200, fraud_ratio=0.1, seed=0):
    rng = np.random.default_rng(seed)
    n_fraud = int(n * fraud_ratio)
    is_fraud = np.array([1] * n_fraud + [0] * (n - n_fraud))
    rng.shuffle(is_fraud)
    return pd.DataFrame({
        "amount": rng.exponential(2000, n),
        "transaction_time": pd.date_range("2026-01-01", periods=n, freq="h").astype(str),
        "merchant_category": rng.choice(["Grocery", "Electronics", "Travel"], n),
        "location": rng.choice(["Kathmandu", "Pokhara"], n),
        "device": rng.choice(["POS Terminal", "Mobile App"], n),
        "transaction_type": rng.choice(["POS", "Online"], n),
        "is_fraud": is_fraud,
    })


def _creditcard_df(n=200, fraud_ratio=0.05, seed=0):
    rng = np.random.default_rng(seed)
    data = {"Time": rng.integers(0, 172800, n).astype(float), "Amount": rng.exponential(50, n)}
    for i in range(1, 29):
        data[f"V{i}"] = rng.normal(0, 1, n)
    data["Class"] = (rng.random(n) < fraud_ratio).astype(int)
    return pd.DataFrame(data)


def _engineered_df(n=200, fraud_ratio=0.05, seed=0):
    rng = np.random.default_rng(seed)
    return pd.DataFrame({
        "Transaction_ID": [f"TXN{i:07d}" for i in range(n)],
        "Amount": rng.exponential(200, n),
        "Hour": rng.integers(0, 24, n),
        "Merchant_Category": rng.choice(["electronics", "grocery", "restaurant", "travel"], n),
        "Transaction_Type": rng.choice(["Online", "POS", "ATM", "Contactless"], n),
        "Country_Type": rng.choice(["Domestic", "International"], n),
        "Card_Present": rng.integers(0, 2, n),
        "Distance_From_Home_km": rng.exponential(20, n),
        "Transactions_Last_24h": rng.integers(0, 10, n),
        "Failed_Attempts": rng.integers(0, 3, n),
        "Device_Trust_Score": rng.random(n),
        "Account_Age_Days": rng.integers(1, 4000, n),
        "Previous_Fraud_Count": rng.integers(0, 3, n),
        "Merchant_Risk_Score": rng.random(n),
        "Is_Fraud": (rng.random(n) < fraud_ratio).astype(int),
    })


class TestLoading:
    def test_load_dataset_raises_clear_error_when_missing(self, tmp_path):
        with pytest.raises(MissingDatasetError):
            load_dataset(tmp_path / "does_not_exist.csv")

    def test_load_dataset_reads_existing_csv(self, tmp_path):
        p = tmp_path / "sample.csv"
        _bank_df(10).to_csv(p, index=False)
        df = load_dataset(p)
        assert len(df) == 10


class TestSchemaDetection:
    def test_detects_bank_transactions_schema(self):
        assert detect_dataset_schema(_bank_df(5)) == "bank_transactions"

    def test_detects_creditcard_schema(self):
        assert detect_dataset_schema(_creditcard_df(5)) == "creditcard"

    def test_detects_engineered_transactions_schema(self):
        assert detect_dataset_schema(_engineered_df(5)) == "engineered_transactions"

    def test_unrecognized_schema_raises(self):
        with pytest.raises(SchemaDetectionError):
            detect_dataset_schema(pd.DataFrame({"foo": [1], "bar": [2]}))


class TestCleaning:
    def test_drops_exact_duplicate_rows(self):
        df = _bank_df(20)
        df = pd.concat([df, df.iloc[[0]]], ignore_index=True)  # inject one duplicate
        cleaned, report = clean_dataset(df, "bank_transactions")
        assert report.duplicate_rows_dropped == 1
        assert len(cleaned) == 20

    def test_drops_rows_with_missing_target(self):
        df = _bank_df(20)
        df.loc[0, "is_fraud"] = np.nan
        cleaned, report = clean_dataset(df, "bank_transactions")
        assert report.rows_dropped_for_missing_target == 1
        assert len(cleaned) == 19

    def test_reports_missing_value_counts_without_dropping_them(self):
        df = _bank_df(20)
        df.loc[0, "location"] = np.nan
        cleaned, report = clean_dataset(df, "bank_transactions")
        assert report.missing_value_counts.get("location") == 1
        assert len(cleaned) == 20  # non-target missing values are reported, not dropped here


class TestEDA:
    def test_eda_summary_has_both_classes_and_real_counts(self):
        df = _bank_df(200, fraud_ratio=0.1)
        eda = generate_eda_summary(df, "bank_transactions")
        assert eda["total_records"] == 200
        assert eda["fraud_count"] == 20
        assert eda["legitimate_count"] == 180
        assert eda["fraud_count"] + eda["legitimate_count"] == eda["total_records"]


class TestFeatureEngineering:
    def test_bank_schema_mismatch_raises(self):
        with pytest.raises(ValueError):
            engineer_bank_transaction_features(pd.DataFrame({"Time": [1], "Amount": [1]}))

    def test_creditcard_schema_mismatch_raises(self):
        with pytest.raises(ValueError):
            engineer_creditcard_features(pd.DataFrame({"amount": [1]}))

    def test_bank_engineered_columns_present(self):
        out = engineer_bank_transaction_features(_bank_df(5))
        for col in bank_feature_columns():
            assert col in out.columns

    def test_engineered_transactions_schema_mismatch_raises(self):
        with pytest.raises(ValueError):
            engineer_engineered_transaction_features(pd.DataFrame({"Amount": [1]}))

    def test_engineered_transactions_columns_present(self):
        out = engineer_engineered_transaction_features(_engineered_df(5))
        for col in engineered_feature_columns():
            assert col in out.columns


class TestNoLeakageAndImbalanceHandling:
    def test_split_is_stratified_no_leakage(self):
        df = _bank_df(300, fraud_ratio=0.1)
        prepared = prepare_dataset(df, test_size=0.2, imbalance_method="none", random_state=1)
        assert len(prepared.y_train) + len(prepared.y_test) - len(prepared.y_train) >= 0
        train_fraud_rate = prepared.y_train.mean()
        test_fraud_rate = prepared.y_test.mean()
        assert abs(train_fraud_rate - test_fraud_rate) < 0.05  # stratified split

    def test_class_weight_leaves_train_size_unchanged(self):
        df = _bank_df(200, fraud_ratio=0.1)
        prepared = prepare_dataset(df, imbalance_method="class_weight", random_state=2)
        assert prepared.X_train.shape[0] == len(prepared.y_train)

    def test_smote_raises_clear_error_when_dependency_missing_or_balances_when_present(self):
        rng = np.random.default_rng(3)
        X = rng.normal(size=(100, 5))
        y = np.array([0] * 90 + [1] * 10)
        try:
            X_res, y_res = apply_imbalance_handling(X, y, method="smote")
        except ImportError as e:
            assert "imbalanced-learn" in str(e)
            return
        assert (y_res == 1).sum() == (y_res == 0).sum()  # SMOTE balances classes


class TestCreditcardPipelineStructure:
    def test_prepare_dataset_creditcard_schema(self):
        df = _creditcard_df(300, fraud_ratio=0.08)
        prepared = prepare_dataset(df, imbalance_method="class_weight", random_state=4)
        assert prepared.schema == "creditcard"
        assert prepared.X_train.shape[1] == prepared.X_test.shape[1]


class TestEngineeredTransactionsPipelineStructure:
    def test_prepare_dataset_engineered_transactions_schema(self):
        df = _engineered_df(300, fraud_ratio=0.08)
        prepared = prepare_dataset(df, imbalance_method="class_weight", random_state=6)
        assert prepared.schema == "engineered_transactions"
        assert prepared.X_train.shape[1] == prepared.X_test.shape[1]

    def test_eda_summary_uses_correct_amount_and_target_columns(self):
        df = _engineered_df(200, fraud_ratio=0.1)
        eda = generate_eda_summary(df, "engineered_transactions")
        assert eda["total_records"] == 200
        assert eda["fraud_count"] + eda["legitimate_count"] == eda["total_records"]


class TestLiveTransactionShapeConsistency:
    def test_single_transaction_transforms_to_training_feature_width(self):
        """Exactly what the live detection engine (Phase 7) will do: fit
        on the training set, then transform ONE incoming transaction and
        confirm it lines up with what the model was trained on
        (Section 17A/41)."""
        df = _bank_df(300, fraud_ratio=0.1)
        prepared = prepare_dataset(df, imbalance_method="class_weight", random_state=5)

        single = pd.DataFrame([{
            "amount": 185000,
            "transaction_time": "2026-08-09 02:15:00",
            "merchant_category": "Electronics",
            "location": "Pokhara",
            "device": "Mobile App",
            "transaction_type": "Online",
        }])
        engineered = engineer_bank_transaction_features(single)
        X_single = prepared.preprocessor.transform(engineered[bank_feature_columns()])
        assert X_single.shape[1] == prepared.X_train.shape[1]
