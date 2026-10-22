"""
tests/test_engineered_dataset.py

The synthetic engineered_transactions generator must produce data that is
(a) schema-valid, (b) reproducible, (c) at the requested fraud rate, and
(d) genuinely LEARNABLE but not trivially separable — a dataset where every model
scores 100% (or 50%) can't be used to compare models.
"""

import numpy as np
import pytest

from scripts.generate_engineered_dataset import generate_engineered_dataset
from src.preprocessing.pipeline import detect_dataset_schema, prepare_dataset

pytestmark = pytest.mark.ml


@pytest.fixture(scope="module")
def df():
    return generate_engineered_dataset(n_rows=8000, fraud_rate=0.03, seed=3)


def test_matches_the_engineered_schema(df):
    assert detect_dataset_schema(df) == "engineered_transactions"
    assert df["Is_Fraud"].isin([0, 1]).all()
    assert df["Transaction_ID"].is_unique
    assert not df.isna().any().any()


def test_fraud_rate_is_close_to_the_request(df):
    assert df["Is_Fraud"].mean() == pytest.approx(0.03, abs=0.008)


def test_is_reproducible_and_seed_sensitive():
    a = generate_engineered_dataset(n_rows=2000, seed=1)
    assert a.equals(generate_engineered_dataset(n_rows=2000, seed=1))
    assert not a["Is_Fraud"].equals(generate_engineered_dataset(n_rows=2000, seed=2)["Is_Fraud"])


def test_value_ranges_are_plausible(df):
    assert (df["Amount"] > 0).all()
    assert df["Hour"].between(0, 23).all()
    assert df["Device_Trust_Score"].between(0, 1).all() and df["Merchant_Risk_Score"].between(0, 1).all()
    assert (df["Card_Present"].isin([0, 1])).all()
    assert (df.loc[df["Transaction_Type"] == "Online", "Card_Present"] == 0).all()


def test_signal_is_learnable_but_not_trivial(df):
    """A linear model should do clearly better than chance yet NOT reach ~1.0."""
    from sklearn.metrics import roc_auc_score

    from src.models import logistic_regression

    p = prepare_dataset(df, imbalance_method="class_weight")
    model = logistic_regression.build_model(class_weight="balanced")
    model.fit(p.X_train, p.y_train)
    auc = roc_auc_score(p.y_test, model.predict_proba(p.X_test)[:, 1])
    assert 0.80 < auc < 0.995


def test_fraud_is_more_likely_when_risk_factors_stack(df):
    risky = (df["Card_Present"] == 0) & (df["Country_Type"] == "International") & (df["Hour"] <= 4)
    assert risky.sum() > 5
    assert df.loc[risky, "Is_Fraud"].mean() > 3 * df["Is_Fraud"].mean()


@pytest.mark.parametrize("kwargs", [{"n_rows": 500}, {"fraud_rate": 0.0}, {"fraud_rate": 0.9}])
def test_rejects_unusable_parameters(kwargs):
    with pytest.raises(ValueError):
        generate_engineered_dataset(**{"n_rows": 2000, **kwargs})


def test_a_lower_signal_makes_the_task_harder():
    from sklearn.metrics import roc_auc_score

    from src.models import logistic_regression

    def auc(signal):
        d = generate_engineered_dataset(n_rows=8000, fraud_rate=0.03, seed=4, signal=signal)
        p = prepare_dataset(d, imbalance_method="class_weight")
        m = logistic_regression.build_model(class_weight="balanced").fit(p.X_train, p.y_train)
        return roc_auc_score(p.y_test, m.predict_proba(p.X_test)[:, 1])

    assert auc(3.0) > auc(1.0) + 0.03
