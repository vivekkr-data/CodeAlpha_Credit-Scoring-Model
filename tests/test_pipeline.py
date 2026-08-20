import numpy as np
import pandas as pd

from src.config import MODEL_FEATURES
from src.feature_engineering import CreditFeatureEngineer
from src.modeling import build_pipeline, candidate_models


def make_sample_data(n=120, seed=7):
    rng = np.random.default_rng(seed)
    data = pd.DataFrame(
        {
            "status": rng.integers(1, 5, n),
            "duration": rng.integers(6, 61, n),
            "credit_history": rng.integers(0, 5, n),
            "purpose": rng.integers(0, 11, n),
            "amount": rng.integers(500, 12000, n),
            "savings": rng.integers(1, 6, n),
            "employment_duration": rng.integers(1, 6, n),
            "installment_rate": rng.integers(1, 5, n),
            "other_debtors": rng.integers(1, 4, n),
            "present_residence": rng.integers(1, 5, n),
            "property": rng.integers(1, 5, n),
            "age": rng.integers(19, 75, n),
            "other_installment_plans": rng.integers(1, 4, n),
            "housing": rng.integers(1, 4, n),
            "number_credits": rng.integers(1, 5, n),
            "job": rng.integers(1, 5, n),
            "people_liable": rng.integers(1, 3, n),
            "telephone": rng.integers(1, 3, n),
        }
    )
    score = (
        (data["duration"] > 30).astype(int)
        + (data["amount"] > 6000).astype(int)
        + (data["status"] == 2).astype(int)
        - (data["savings"] >= 4).astype(int)
    )
    probability = 1 / (1 + np.exp(-(score - 1.4)))
    y = (rng.random(n) < probability).astype(int)
    return data[MODEL_FEATURES], y


def test_feature_engineering_adds_expected_columns():
    X, _ = make_sample_data(10)
    transformed = CreditFeatureEngineer().fit_transform(X)
    assert "amount_per_month" in transformed.columns
    assert "duration_years" in transformed.columns
    assert "age_at_loan_end" in transformed.columns
    assert "credit_load_proxy" in transformed.columns


def test_logistic_pipeline_fits_and_predicts_probability():
    X, y = make_sample_data()
    model = build_pipeline(candidate_models()["Logistic Regression"])
    model.fit(X, y)
    probabilities = model.predict_proba(X.iloc[:5])
    assert probabilities.shape == (5, 2)
    assert np.all((probabilities >= 0) & (probabilities <= 1))
