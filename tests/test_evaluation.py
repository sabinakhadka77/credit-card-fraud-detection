"""
tests/test_evaluation.py

Section 19: confusion matrix, ROC curve, PR curve, model comparison,
feature importance — using genuinely ambiguous synthetic data (not the
too-easy demo dataset) so the tests prove the machinery discriminates
correctly, not just that it runs.
"""

import numpy as np
import pytest

from src.evaluation.confusion_matrix import build_confusion_matrix, confusion_matrix_figure
from src.evaluation.metrics import compute_classification_metrics, pr_curve_data, roc_curve_data
from src.evaluation.model_comparison import (
    build_comparison_table,
    feature_importance_figure,
    get_feature_importance,
    metric_comparison_bar_chart,
    pr_curve_comparison_figure,
    roc_curve_comparison_figure,
    select_best_model,
)

pytestmark = pytest.mark.evaluation


def _weak_and_strong(seed=7, n=500):
    rng = np.random.default_rng(seed)
    y_true = (rng.random(n) < 0.15).astype(int)
    proba_weak = np.clip(y_true * 0.5 + rng.normal(0, 0.35, n) + 0.2, 0, 1)
    proba_strong = np.clip(y_true * 0.8 + rng.normal(0, 0.15, n) + 0.1, 0, 1)
    pred_weak = (proba_weak >= 0.5).astype(int)
    pred_strong = (proba_strong >= 0.5).astype(int)
    return y_true, (pred_weak, proba_weak), (pred_strong, proba_strong)


class TestConfusionMatrix:
    def test_matches_manual_counts(self):
        y_true = np.array([0, 0, 1, 1, 1])
        y_pred = np.array([0, 1, 1, 0, 1])
        cm = build_confusion_matrix(y_true, y_pred)
        assert cm["true_negatives"] == 1
        assert cm["false_positives"] == 1
        assert cm["false_negatives"] == 1
        assert cm["true_positives"] == 2

    def test_figure_renders_without_error(self):
        y_true, (pred_weak, _), _ = _weak_and_strong()
        fig = confusion_matrix_figure(y_true, pred_weak, "Test Model")
        assert fig is not None
        assert len(fig.axes) == 1


class TestCurves:
    def test_stronger_model_has_higher_roc_and_pr_auc(self):
        y_true, (_, proba_weak), (_, proba_strong) = _weak_and_strong()
        roc_weak = roc_curve_data(y_true, proba_weak)
        roc_strong = roc_curve_data(y_true, proba_strong)
        pr_weak = pr_curve_data(y_true, proba_weak)
        pr_strong = pr_curve_data(y_true, proba_strong)

        assert roc_strong["auc"] > roc_weak["auc"]
        assert pr_strong["auc"] > pr_weak["auc"]
        assert len(roc_weak["fpr"]) > 0 and len(roc_weak["tpr"]) > 0

    def test_single_class_evaluation_set_does_not_crash(self):
        y_true = np.array([0, 0, 0, 0])
        y_proba = np.array([0.1, 0.2, 0.3, 0.4])
        roc = roc_curve_data(y_true, y_proba)
        pr = pr_curve_data(y_true, y_proba)
        assert roc["fpr"] == [] and np.isnan(roc["auc"])
        assert pr["recall"] == [] and np.isnan(pr["auc"])


class TestModelComparisonAndBestModel:
    def test_comparison_table_has_one_row_per_model(self):
        y_true, (pred_weak, proba_weak), (pred_strong, proba_strong) = _weak_and_strong()
        m_weak = compute_classification_metrics(y_true, pred_weak, proba_weak)
        m_strong = compute_classification_metrics(y_true, pred_strong, proba_strong)
        df = build_comparison_table({"weak_model": m_weak, "strong_model": m_strong})
        assert len(df) == 2
        assert set(df["model_name"]) == {"weak_model", "strong_model"}

    def test_best_model_is_not_chosen_by_accuracy_alone(self):
        """A model with slightly higher accuracy but much worse recall on
        the minority (fraud) class must NOT win over a model with better
        F1/PR-AUC (Section 19)."""
        y_true = np.array([0] * 90 + [1] * 10)
        # "high accuracy" model: predicts almost everything as legitimate
        pred_high_acc = np.array([0] * 95 + [1] * 5)
        proba_high_acc = np.where(pred_high_acc == 1, 0.9, 0.1).astype(float)
        # "balanced" model: catches more fraud at the cost of a few false positives
        pred_balanced = np.array([0] * 82 + [1] * 18)
        proba_balanced = np.where(pred_balanced == 1, 0.85, 0.15).astype(float)

        m_high_acc = compute_classification_metrics(y_true, pred_high_acc, proba_high_acc)
        m_balanced = compute_classification_metrics(y_true, pred_balanced, proba_balanced)

        assert m_high_acc.accuracy >= m_balanced.accuracy  # confirm the setup is realistic
        best = select_best_model({"high_accuracy": m_high_acc, "balanced": m_balanced})
        assert best == "balanced"  # F1/recall-driven choice, not accuracy-driven

    def test_select_best_model_empty_returns_none(self):
        assert select_best_model({}) is None


class TestFeatureImportance:
    def test_tree_model_feature_importances(self):
        from sklearn.tree import DecisionTreeClassifier

        rng = np.random.default_rng(1)
        X = rng.normal(size=(200, 4))
        y = (X[:, 0] > 0).astype(int)  # feature 0 should dominate importance
        model = DecisionTreeClassifier(random_state=0).fit(X, y)

        pairs = get_feature_importance(model, ["f0", "f1", "f2", "f3"])
        assert pairs is not None
        assert pairs[0][0] == "f0"  # most important feature correctly identified

    def test_linear_model_uses_coefficients(self):
        from sklearn.linear_model import LogisticRegression

        rng = np.random.default_rng(2)
        X = rng.normal(size=(200, 3))
        y = (X[:, 1] > 0).astype(int)
        model = LogisticRegression().fit(X, y)

        pairs = get_feature_importance(model, ["a", "b", "c"])
        assert pairs is not None
        assert pairs[0][0] == "b"

    def test_unsupported_model_returns_none(self):
        class NoImportanceModel:
            pass

        assert get_feature_importance(NoImportanceModel(), ["a", "b"]) is None

    def test_mismatched_lengths_returns_none_instead_of_guessing(self):
        from sklearn.tree import DecisionTreeClassifier

        rng = np.random.default_rng(3)
        X = rng.normal(size=(50, 4))
        y = (X[:, 0] > 0).astype(int)
        model = DecisionTreeClassifier(random_state=0).fit(X, y)

        assert get_feature_importance(model, ["only_one_name"]) is None

    def test_feature_importance_figure_renders(self):
        from sklearn.ensemble import RandomForestClassifier

        rng = np.random.default_rng(4)
        X = rng.normal(size=(100, 3))
        y = (X[:, 2] > 0).astype(int)
        model = RandomForestClassifier(n_estimators=10, random_state=0).fit(X, y)

        fig = feature_importance_figure(model, ["x", "y", "z"], "Test Model")
        assert fig is not None


class TestComparisonCharts:
    def test_roc_and_pr_comparison_figures_render(self):
        y_true, (_, proba_weak), (_, proba_strong) = _weak_and_strong()
        roc_data = {"weak": roc_curve_data(y_true, proba_weak), "strong": roc_curve_data(y_true, proba_strong)}
        pr_data = {"weak": pr_curve_data(y_true, proba_weak), "strong": pr_curve_data(y_true, proba_strong)}

        fig1 = roc_curve_comparison_figure(roc_data)
        fig2 = pr_curve_comparison_figure(pr_data)
        assert fig1 is not None and fig2 is not None

    def test_metric_bar_chart_renders(self):
        y_true, (pred_weak, proba_weak), (pred_strong, proba_strong) = _weak_and_strong()
        m_weak = compute_classification_metrics(y_true, pred_weak, proba_weak)
        m_strong = compute_classification_metrics(y_true, pred_strong, proba_strong)
        df = build_comparison_table({"weak_model": m_weak, "strong_model": m_strong})

        fig = metric_comparison_bar_chart(df)
        assert fig is not None
