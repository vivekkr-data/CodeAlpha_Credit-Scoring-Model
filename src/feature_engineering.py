from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin


class CreditFeatureEngineer(BaseEstimator, TransformerMixin):
    """Create simple, interpretable features from loan amount, term, and age."""

    def fit(self, X, y=None):
        return self

    def transform(self, X):
        data = X.copy()
        duration = pd.to_numeric(data["duration"], errors="coerce").clip(lower=1)
        amount = pd.to_numeric(data["amount"], errors="coerce")
        age = pd.to_numeric(data["age"], errors="coerce")

        data["amount_per_month"] = amount / duration
        data["duration_years"] = duration / 12.0
        data["age_at_loan_end"] = age + data["duration_years"]
        data["credit_load_proxy"] = (
            pd.to_numeric(data["number_credits"], errors="coerce")
            * pd.to_numeric(data["installment_rate"], errors="coerce")
        )

        data.replace([np.inf, -np.inf], np.nan, inplace=True)
        return data
