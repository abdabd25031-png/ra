"""Reusable, leakage-safe preprocessing for the Iraq dust-storm dataset (Track 1).

Everything that *learns* a parameter (medians, scaling statistics, category
levels) lives inside scikit-learn estimators, so it is fitted only on the data
passed to ``fit``. Used inside ``cross_val_score`` / ``GridSearchCV`` the
parameters are therefore learned on the training fold only.

Deterministic rules with no learned parameters (governorate spelling
normalisation, physical-range validation) are also exposed as transformers so
the same pipeline can be applied to raw, uncleaned input (for example in a
front end).
"""
from __future__ import annotations

import re
import unicodedata

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer
from sklearn.impute import KNNImputer, SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

# --------------------------------------------------------------------------- #
# Schema
# --------------------------------------------------------------------------- #
ID_COL = "Record_ID"
DATE_COL = "Date"
GOV_COL = "Governorate"
TARGET_COL = "Dust_Storm"

# Column names exactly as they appear in the provided CSV files.
NUM_COLS = [
    "Temperature_C",
    "Humidity_Pct",
    "Wind_Speed_kmh",
    "Pressure_hPa",
    "NDVI_Index",
    "PM10_ug_m3",
]
# Names used in the competition PDF for the same columns (documentation only).
PDF_COLUMN_NAMES = {
    "Temperature_C": "Temp_C",
    "Humidity_Pct": "Humidity_Pct",
    "Wind_Speed_kmh": "Wind_Speed_kmh",
    "Pressure_hPa": "Pressure_hPa",
    "NDVI_Index": "NDVI_Index",
    "PM10_ug_m3": "PM10_ugm3",
}
CAT_COLS = [GOV_COL]
# Record_ID is an identifier (PDF: "not used as a model input"); Date is not part
# of the PDF feature schema, so neither is a model feature.
FEATURE_COLS = NUM_COLS + CAT_COLS
NON_FEATURE_COLS = [ID_COL, DATE_COL, TARGET_COL]

# Canonical spelling follows the competition PDF example list.
CANONICAL_GOVERNORATES = ("Anbar", "Baghdad", "Basra", "Dhi_Qar", "Nineveh")

# --------------------------------------------------------------------------- #
# Physical validity bounds (inclusive). Values outside are physically impossible
# or implausible for a surface observation and are converted to NaN.
# Extreme values *inside* the bounds are kept: they can be real dust events.
# --------------------------------------------------------------------------- #
PHYSICAL_BOUNDS: dict[str, dict] = {
    "Temperature_C": {
        "min": -30.0,
        "max": 56.7,
        "unit": "degC",
        "rationale": (
            "Daily maximum air temperature. Upper bound = 56.7 degC, the highest "
            "air temperature recognised by the WMO anywhere on Earth; the PDF "
            "itself names temperatures above 100 degC as illogical. Lower bound "
            "-30 degC is a generous envelope for a daily maximum in Iraq."
        ),
    },
    "Humidity_Pct": {
        "min": 0.0,
        "max": 100.0,
        "unit": "%",
        "rationale": "Relative humidity is bounded to 0-100 % by definition (PDF: negative humidity is illogical).",
    },
    "Wind_Speed_kmh": {
        "min": 0.0,
        "max": 200.0,
        "unit": "km/h",
        "rationale": (
            "Wind speed cannot be negative. 200 km/h is far above any sustained "
            "surface wind outside tropical cyclones; values of 480-620 km/h also "
            "exceed the WMO world-record gust (408 km/h)."
        ),
    },
    "Pressure_hPa": {
        "min": 870.0,
        "max": 1085.0,
        "unit": "hPa",
        "rationale": "Envelope of the WMO world-record extremes of sea-level pressure (~870 and ~1084 hPa).",
    },
    "NDVI_Index": {
        "min": 0.0,
        "max": 1.0,
        "unit": "index",
        "rationale": "The competition PDF defines NDVI as ranging logically from 0.0 (bare land) to 1.0 (dense cover).",
    },
    "PM10_ug_m3": {
        "min": 0.0,
        "max": None,
        "unit": "ug/m3",
        "rationale": (
            "A mass concentration cannot be negative. No upper bound: very high "
            "PM10 is exactly what a dust storm produces."
        ),
    },
}

# --------------------------------------------------------------------------- #
# Governorate normalisation
# --------------------------------------------------------------------------- #
_ARABIC_FOLD = str.maketrans({"أ": "ا", "إ": "ا", "آ": "ا", "ة": "ه", "ى": "ي", "ـ": ""})

_GOV_ALIASES = {
    # English variants (keys are already folded: lower case, '_'/'-' -> space)
    "anbar": "Anbar", "al anbar": "Anbar", "alanbar": "Anbar",
    "baghdad": "Baghdad", "bagdad": "Baghdad",
    "basra": "Basra", "basrah": "Basra", "al basra": "Basra", "al basrah": "Basra",
    "dhi qar": "Dhi_Qar", "dhiqar": "Dhi_Qar", "thi qar": "Dhi_Qar", "di qar": "Dhi_Qar",
    "nineveh": "Nineveh", "ninawa": "Nineveh", "ninewa": "Nineveh", "nineva": "Nineveh",
    # Arabic variants (keys folded with _ARABIC_FOLD)
    "الانبار": "Anbar", "انبار": "Anbar",
    "بغداد": "Baghdad",
    "البصره": "Basra", "بصره": "Basra",
    "ذي قار": "Dhi_Qar", "ذيقار": "Dhi_Qar",
    "نينوي": "Nineveh",
}


def governorate_key(value) -> str | None:
    """Fold a raw governorate string to a lookup key (case, spaces, '_', Arabic letter forms)."""
    if value is None or (isinstance(value, float) and np.isnan(value)):
        return None
    text = unicodedata.normalize("NFKC", str(value))
    text = text.translate(_ARABIC_FOLD).lower()
    text = re.sub(r"[_\-]+", " ", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text or None


def normalize_governorate(value):
    """Return the canonical governorate name, or ``np.nan`` if missing / unrecognised."""
    key = governorate_key(value)
    if key is None:
        return np.nan
    return _GOV_ALIASES.get(key, np.nan)


def coerce_numeric(frame: pd.DataFrame, columns=NUM_COLS) -> pd.DataFrame:
    out = frame.copy()
    for col in columns:
        if col in out.columns:
            out[col] = pd.to_numeric(out[col], errors="coerce").astype(float)
    return out


def physical_violation_mask(series: pd.Series, column: str) -> pd.Series:
    """True where a (numeric) value lies outside the physical bounds of ``column``."""
    bounds = PHYSICAL_BOUNDS[column]
    values = pd.to_numeric(series, errors="coerce")
    mask = pd.Series(False, index=series.index)
    if bounds["min"] is not None:
        mask |= values < bounds["min"]
    if bounds["max"] is not None:
        mask |= values > bounds["max"]
    return mask & values.notna()


# --------------------------------------------------------------------------- #
# Transformers
# --------------------------------------------------------------------------- #
class GovernorateNormalizer(BaseEstimator, TransformerMixin):
    """Map every spelling variant of a governorate to its canonical name (stateless)."""

    def __init__(self, column: str = GOV_COL):
        self.column = column

    def fit(self, X, y=None):
        return self

    def transform(self, X):
        out = pd.DataFrame(X).copy()
        if self.column in out.columns:
            out[self.column] = out[self.column].map(normalize_governorate).astype(object)
        return out


class PhysicalRangeValidator(BaseEstimator, TransformerMixin):
    """Coerce numeric columns and set physically impossible values to NaN (stateless)."""

    def __init__(self, columns=None):
        self.columns = columns

    def fit(self, X, y=None):
        return self

    def transform(self, X):
        cols = self.columns or NUM_COLS
        out = coerce_numeric(pd.DataFrame(X), cols)
        for col in cols:
            if col in out.columns:
                out.loc[physical_violation_mask(out[col], col), col] = np.nan
        return out


class GroupMedianImputer(BaseEstimator, TransformerMixin):
    """Fill numeric NaN with the median of the same governorate (learned in ``fit``).

    Falls back to the global training median when the governorate is missing,
    unseen, or has no observed value for that column.
    """

    def __init__(self, group_col: str = GOV_COL, columns=None):
        self.group_col = group_col
        self.columns = columns

    def fit(self, X, y=None):
        df = coerce_numeric(pd.DataFrame(X), self.columns or NUM_COLS)
        self.columns_ = list(self.columns or NUM_COLS)
        self.global_medians_ = df[self.columns_].median()
        self.group_medians_ = df.groupby(self.group_col, dropna=True)[self.columns_].median()
        return self

    def transform(self, X):
        df = coerce_numeric(pd.DataFrame(X), self.columns_)
        groups = df[self.group_col] if self.group_col in df.columns else pd.Series(np.nan, index=df.index)
        for col in self.columns_:
            group_fill = groups.map(self.group_medians_[col])
            df[col] = df[col].fillna(group_fill).fillna(self.global_medians_[col])
        return df

    def get_feature_names_out(self, input_features=None):
        return np.asarray(input_features if input_features is not None else self.columns_, dtype=object)


# --------------------------------------------------------------------------- #
# Pipeline factory
# --------------------------------------------------------------------------- #
NUMERIC_STRATEGIES = ("group_median", "median", "mean", "knn")


def build_preprocessor(
    numeric_strategy: str = "group_median",
    include_validation: bool = True,
    scale: bool = True,
    knn_neighbors: int = 5,
) -> Pipeline:
    """Build the full preprocessing pipeline.

    Steps: [governorate normalisation -> physical-range validation] ->
    numeric imputation -> StandardScaler, and categorical most-frequent
    imputation -> OneHotEncoder(handle_unknown="ignore").
    Record_ID, Date and Dust_Storm are dropped (``remainder="drop"``).
    """
    if numeric_strategy not in NUMERIC_STRATEGIES:
        raise ValueError(f"numeric_strategy must be one of {NUMERIC_STRATEGIES}")

    steps = []
    if include_validation:
        steps += [("normalize_governorate", GovernorateNormalizer()), ("physical_range", PhysicalRangeValidator())]
    if numeric_strategy == "group_median":
        steps.append(("group_median_impute", GroupMedianImputer()))

    if numeric_strategy == "knn":
        # KNN needs comparable scales for its distance; output stays standardised.
        num_steps = [("scale", StandardScaler()), ("impute", KNNImputer(n_neighbors=knn_neighbors))]
    else:
        # For "group_median" this SimpleImputer is a no-op safety net.
        simple = "median" if numeric_strategy in ("median", "group_median") else "mean"
        num_steps = [("impute", SimpleImputer(strategy=simple))]
        if scale:
            num_steps.append(("scale", StandardScaler()))

    cat_pipeline = Pipeline(
        [
            ("impute", SimpleImputer(strategy="most_frequent")),
            ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
        ]
    )
    columns = ColumnTransformer(
        [("num", Pipeline(num_steps), NUM_COLS), ("cat", cat_pipeline, CAT_COLS)],
        remainder="drop",
        verbose_feature_names_out=False,
    )
    steps.append(("columns", columns))
    return Pipeline(steps)


def fit_imputer_and_complete(train: pd.DataFrame, others: list[pd.DataFrame], strategy: str):
    """Fit an *unscaled* imputer on ``train`` only and complete ``train`` and ``others``.

    Used to write the human-readable cleaned CSVs. Returns (completed_train,
    [completed_other, ...], fitted_parameters_dict).
    """
    train = coerce_numeric(train)
    others = [coerce_numeric(o) for o in others]

    gov_mode = train[GOV_COL].mode(dropna=True).iloc[0]
    params: dict = {"strategy": strategy, "governorate_mode": gov_mode}

    if strategy == "group_median":
        imp = GroupMedianImputer().fit(train)
        params["global_medians"] = imp.global_medians_.round(4).to_dict()
        params["group_medians"] = imp.group_medians_.round(4).to_dict(orient="index")
        fill = imp.transform
    elif strategy in ("median", "mean"):
        stats = train[NUM_COLS].median() if strategy == "median" else train[NUM_COLS].mean()
        params[f"global_{strategy}s"] = stats.round(4).to_dict()

        def fill(df, _stats=stats):
            out = df.copy()
            out[NUM_COLS] = out[NUM_COLS].fillna(_stats)
            return out
    elif strategy == "knn":
        mu, sd = train[NUM_COLS].mean(), train[NUM_COLS].std(ddof=0).replace(0, 1)
        knn = KNNImputer(n_neighbors=5).fit((train[NUM_COLS] - mu) / sd)
        params["knn_neighbors"] = 5

        def fill(df, _knn=knn, _mu=mu, _sd=sd):
            out = df.copy()
            z = _knn.transform((out[NUM_COLS] - _mu) / _sd)
            out[NUM_COLS] = z * _sd.values + _mu.values
            return out
    else:
        raise ValueError(strategy)

    def complete(df):
        out = fill(df)
        out[GOV_COL] = out[GOV_COL].fillna(gov_mode)
        return out

    return complete(train), [complete(o) for o in others], params
