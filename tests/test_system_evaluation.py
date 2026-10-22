"""
tests/test_system_evaluation.py

Covers the ML-vs-full-system evaluation: the arithmetic is checked on tiny
hand-made arrays (so the expected numbers can be verified by eye), and one small
sandboxed end-to-end run proves the real engine is used and that the app's own
model paths are left untouched afterwards.
"""

import numpy as np
import pandas as pd
import pytest

import config.settings as settings
import src.models.predictor as predictor
import src.models.trainer as trainer
from src.evaluation.system_evaluation import (
    binary_metrics,
    load_result,
    run_system_evaluation,
    save_result,
    score_aucs,
    summarise_replay,
    to_markdown,
)

pytestmark = pytest.mark.evaluation


class TestBinaryMetrics:
    def test_hand_checked_counts(self):
        y = np.array([1, 1, 1, 0, 0, 0, 0, 0, 0, 0])
        flagged = np.array([1, 1, 0, 1, 0, 0, 0, 0, 0, 0])
        m = binary_metrics(y, flagged)
        assert (m["tp"], m["fp"], m["fn"], m["tn"]) == (2, 1, 1, 6)
        assert m["precision"] == pytest.approx(2 / 3)
        assert m["recall"] == pytest.approx(2 / 3)
        assert m["f1"] == pytest.approx(2 / 3)
        assert m["false_positive_rate"] == pytest.approx(1 / 7)
        assert m["flagged"] == 3 and m["flagged_per_1000"] == pytest.approx(300.0)

    def test_nothing_flagged_is_safe(self):
        m = binary_metrics(np.array([1, 0, 0]), np.array([0, 0, 0]))
        assert m["precision"] == 0.0 and m["recall"] == 0.0 and m["f1"] == 0.0

    def test_empty_input_is_safe(self):
        assert binary_metrics(np.array([]), np.array([]))["flagged_per_1000"] == 0.0

    def test_score_aucs_perfect_and_single_class(self):
        assert score_aucs(np.array([0, 0, 1, 1]), np.array([0.1, 0.2, 0.8, 0.9]))["roc_auc"] == 1.0
        assert np.isnan(score_aucs(np.array([0, 0, 0]), np.array([0.1, 0.2, 0.3]))["roc_auc"])


def _replay():
    # 6 rows: 3 fraud. The first two rows belong to a customer with no history yet.
    return pd.DataFrame({
        "is_fraud":       [1, 0, 1, 1, 0, 0],
        "fraud_type":     ["stealth", "", "takeover", "stealth", "", ""],
        "ml_probability": [0.05, 0.10, 0.90, 0.10, 0.10, 0.05],
        "ml_flagged":     [False, False, True, False, False, False],
        "rule_score":     [0.20, 0.10, 0.95, 0.45, 0.10, 0.05],
        "risk_level":     ["LOW", "LOW", "CRITICAL", "MEDIUM", "LOW", "LOW"],
        "prior_txns":     [0, 1, 6, 7, 8, 9],
    })


class TestSummariseReplay:
    def test_system_can_beat_ml_only_where_a_rule_lifts_the_score(self):
        s = summarise_replay(_replay())
        est = s["established_customers"]          # rows with >= 5 prior txns -> last 4 rows
        assert est["n"] == 4 and est["n_fraud"] == 2
        assert est["ml_alone"]["recall"] == pytest.approx(0.5)
        assert est["system_alerts"]["recall"] == pytest.approx(0.5)              # CRITICAL only
        assert est["system_review_and_alerts"]["recall"] == pytest.approx(1.0)   # MEDIUM counts too

    def test_all_transactions_block_uses_every_row(self):
        assert summarise_replay(_replay())["all_transactions"]["n"] == 6

    def test_per_typology_recall_and_rule_diagnostics(self):
        stealth = summarise_replay(_replay())["all_transactions"]["per_fraud_type"]["stealth"]
        assert stealth["n"] == 2
        assert stealth["ml_recall"] == 0.0
        assert stealth["system_review_recall"] == pytest.approx(0.5)
        assert stealth["rules_fired_share"] == pytest.approx(1.0)      # 0.05->0.20 and 0.10->0.45
        assert stealth["mean_ml_probability"] == pytest.approx(0.075)

    def test_no_established_customers_gives_an_empty_block_not_a_crash(self):
        df = _replay()
        df["prior_txns"] = 0
        assert summarise_replay(df)["established_customers"] == {"n": 0}


@pytest.fixture(scope="module")
def result_and_paths():
    before = (settings.model_path, trainer.model_path, predictor.model_path)
    result = run_system_evaluation(n_customers=20, n_train=500, n_eval=250)
    after = (settings.model_path, trainer.model_path, predictor.model_path)
    return result, before, after


class TestEndToEndSandbox:

    def test_real_engine_produces_both_blocks_and_all_decision_rules(self, result_and_paths):
        result, _, _ = result_and_paths
        block = result["all_transactions"]
        assert block["n"] == 250
        assert {"ml_alone", "system_alerts", "system_review_and_alerts"} <= set(block)
        assert 0.0 <= block["system_alerts"]["precision"] <= 1.0

    def test_app_model_paths_are_restored_afterwards(self, result_and_paths):
        _, before, after = result_and_paths
        assert before == after

    def test_evaluation_uses_a_different_dataset_from_training(self, result_and_paths):
        result, _, _ = result_and_paths
        assert result["train"]["seed"] != result["evaluation"]["seed"]

    def test_round_trips_through_json_and_renders_markdown(self, result_and_paths, tmp_path):
        result, _, _ = result_and_paths
        save_result(result, tmp_path)
        loaded = load_result(tmp_path)
        assert loaded["model"] == result["model"]
        md = to_markdown(loaded)
        assert "ML model alone" in md and "different operating points" in md

    def test_missing_result_file_returns_none(self, tmp_path):
        assert load_result(tmp_path) is None
