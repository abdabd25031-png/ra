"""Cleaning and feature engineering, saved inside the sklearn Pipeline."""
import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin

from src.config import NUMERIC, VALID_RANGES
from src.preprocessing import normalize_governorate

TIME_NUMERIC = ["month_sin", "month_cos"]
CATEGORICAL = ["Governorate", "season"]
_SEASONS = {12: "winter", 1: "winter", 2: "winter", 3: "spring", 4: "spring", 5: "spring",
            6: "summer", 7: "summer", 8: "summer", 9: "autumn", 10: "autumn", 11: "autumn"}


def clean(df):
    """Unify governorate names and turn physically impossible readings into NaN."""
    out = df.copy()
    out["Governorate"] = out["Governorate"].map(normalize_governorate)
    for col, (lo, hi) in VALID_RANGES.items():
        values = pd.to_numeric(out[col], errors="coerce").astype(float)
        out[col] = values.where(values.between(lo, hi))
    return out


class CleanAndEngineer(BaseEstimator, TransformerMixin):
    """Stateless: learns nothing from data."""

    def fit(self, X, y=None):
        self.is_fitted_ = True
        return self

    def transform(self, X):
        out = clean(X)
        month = pd.to_datetime(out["Date"], errors="coerce").dt.month
        # Cyclical encoding keeps December next to January.
        out["month_sin"] = np.sin(2 * np.pi * month / 12)
        out["month_cos"] = np.cos(2 * np.pi * month / 12)
        out["season"] = month.map(_SEASONS)
        return out[CATEGORICAL + TIME_NUMERIC + NUMERIC]
