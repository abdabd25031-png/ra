"""Cleaning and feature engineering, saved inside the sklearn Pipeline."""
import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin

from src.config import NUMERIC, VALID_RANGES

_GOV = {
    "baghdad": "Baghdad", "بغداد": "Baghdad",
    "basra": "Basra", "البصرة": "Basra",
    "anbar": "Anbar", "الأنبار": "Anbar",
    "nineveh": "Nineveh", "نينوى": "Nineveh",
    "dhi qar": "Dhi_Qar", "ذي قار": "Dhi_Qar",
}


def normalize_governorate(value):
    if pd.isna(value):
        return np.nan
    text = " ".join(str(value).replace("_", " ").split())
    return _GOV.get(text.lower(), text)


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
        date = pd.to_datetime(out["Date"], errors="coerce")
        out["month"] = date.dt.month
        out["day_of_year"] = date.dt.dayofyear
        out["season"] = date.dt.month.map(
            {12: "winter", 1: "winter", 2: "winter", 3: "spring", 4: "spring", 5: "spring",
             6: "summer", 7: "summer", 8: "summer", 9: "autumn", 10: "autumn", 11: "autumn"})
        return out[["Governorate", "season", "month", "day_of_year"] + NUMERIC]
