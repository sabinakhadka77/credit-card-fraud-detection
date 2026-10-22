"""
tests/test_reports.py

Phase 10d / Section 32: src/reports/report_generator.py. Every assertion
here checks against REAL output (file exists, contains expected rows,
grows when more data is fed in) rather than mocking the report content,
since Section 42 requires reports never fabricate numbers.
"""

from __future__ import annotations

import json

import pytest

from src.database import crud
from src.reports import report_generator as rg

pytestmark = pytest.mark.database


@pytest.fixture
def sample_data(temp_db):
    crud.create_customer("CUST001", "Ram Sharma", db_path=temp_db)
    crud.create_card("CARD001", "CUST001", "4521", "Visa Debit", db_path=temp_db)

    crud.create_transaction(
        transaction_id="TXN001", customer_id="CUST001", card_id="CARD001", amount=1000,
        transaction_time="2026-08-01 10:00:00", merchant="City Mart", merchant_category="Grocery",
        location="Kathmandu", transaction_type="POS", device="Mobile App", status="APPROVED",
        db_path=temp_db,
    )
    crud.create_fraud_prediction(
        transaction_id="TXN001", model_name="random_forest", prediction=0,
        fraud_probability=0.05, risk_level="LOW", db_path=temp_db,
    )

    crud.create_transaction(
        transaction_id="TXN002", customer_id="CUST001", card_id="CARD001", amount=185000,
        transaction_time="2026-08-02 02:00:00", merchant="Unknown Electronics",
        merchant_category="Electronics", location="Unknown", transaction_type="Online",
        device="Web Browser", status="ALERT", db_path=temp_db,
    )
    crud.create_fraud_prediction(
        transaction_id="TXN002", model_name="random_forest", prediction=1,
        fraud_probability=0.95, risk_level="CRITICAL", db_path=temp_db,
    )
    crud.create_fraud_case(
        transaction_id="TXN002", customer_id="CUST001", fraud_probability=0.95,
        risk_level="CRITICAL", db_path=temp_db,
    )
    return temp_db


class TestTransactionReport:
    def test_csv_contains_all_transactions_with_customer_names(self, sample_data, tmp_path, monkeypatch):
        monkeypatch.setattr(rg, "GENERATED_REPORTS_DIR", tmp_path)
        path = rg.generate_transaction_report_csv(db_path=sample_data)
        assert path.exists()
        content = path.read_text()
        assert "TXN001" in content
        assert "TXN002" in content
        assert "Ram Sharma" in content  # never a bare customer_id (Section 7)

    def test_csv_respects_date_filter(self, sample_data, tmp_path, monkeypatch):
        monkeypatch.setattr(rg, "GENERATED_REPORTS_DIR", tmp_path)
        path = rg.generate_transaction_report_csv(
            date_from="2026-08-01 00:00:00", date_to="2026-08-01 23:59:59", db_path=sample_data,
        )
        content = path.read_text()
        assert "TXN001" in content
        assert "TXN002" not in content


class TestFraudReport:
    def test_csv_has_real_summary_numbers(self, sample_data, tmp_path, monkeypatch):
        monkeypatch.setattr(rg, "GENERATED_REPORTS_DIR", tmp_path)
        path = rg.generate_fraud_report_csv(db_path=sample_data)
        content = path.read_text()
        assert "Total Transactions,2" in content
        assert "Fraud Detected,1" in content
        assert "Fraud Cases,1" in content
        assert "TXN002" in content  # the case row itself

    def test_csv_empty_db_no_crash(self, temp_db, tmp_path, monkeypatch):
        monkeypatch.setattr(rg, "GENERATED_REPORTS_DIR", tmp_path)
        path = rg.generate_fraud_report_csv(db_path=temp_db)
        assert path.exists()
        assert "Total Transactions,0" in path.read_text()


class TestModelEvaluationReport:
    def test_pdf_generated_with_no_trained_models(self, tmp_path, monkeypatch):
        monkeypatch.setattr(rg, "GENERATED_REPORTS_DIR", tmp_path)
        path = rg.generate_model_evaluation_report_pdf()
        assert path.exists()
        assert path.stat().st_size > 0

    def test_pdf_larger_with_a_trained_model(self, tmp_path, monkeypatch):
        monkeypatch.setattr(rg, "GENERATED_REPORTS_DIR", tmp_path)
        empty_path = rg.generate_model_evaluation_report_pdf()
        empty_size = empty_path.stat().st_size

        models_dir = tmp_path / "models"
        models_dir.mkdir()

        def fake_meta_path(key):
            return models_dir / f"{key}_meta.json"

        monkeypatch.setattr(rg, "model_meta_path", fake_meta_path)
        meta = {
            "metrics": {
                "accuracy": 0.98, "precision": 0.91, "recall": 0.85, "f1_score": 0.88,
                "roc_auc": 0.97, "pr_auc": 0.90,
                "true_negatives": 900, "false_positives": 5, "false_negatives": 15, "true_positives": 80,
            }
        }
        fake_meta_path("random_forest").write_text(json.dumps(meta))

        populated_path = rg.generate_model_evaluation_report_pdf()
        assert populated_path.stat().st_size > empty_size

    def test_never_fabricates_metrics(self, tmp_path, monkeypatch):
        """The report must reflect exactly the stored metrics, not invent
        different numbers (Section 42)."""
        monkeypatch.setattr(rg, "GENERATED_REPORTS_DIR", tmp_path)
        models_dir = tmp_path / "models"
        models_dir.mkdir()

        def fake_meta_path(key):
            return models_dir / f"{key}_meta.json"

        monkeypatch.setattr(rg, "model_meta_path", fake_meta_path)
        meta = {
            "metrics": {
                "accuracy": 0.5, "precision": 0.5, "recall": 0.5, "f1_score": 0.5,
                "roc_auc": 0.5, "pr_auc": 0.5,
                "true_negatives": 1, "false_positives": 1, "false_negatives": 1, "true_positives": 1,
            }
        }
        fake_meta_path("logistic_regression").write_text(json.dumps(meta))

        results = rg._load_trained_metrics()
        assert results["logistic_regression"].accuracy == 0.5
        assert results["logistic_regression"].true_positives == 1
