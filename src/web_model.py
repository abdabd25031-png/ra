"""Rebuild the selected model inside the browser (GitHub Pages / stlite).

The pickled models/model.joblib is tied to the scikit-learn version it was saved
with. The browser runtime (Pyodide) ships its own scikit-learn, so the web build
re-fits the same selected configuration on the same temporal training split
instead of unpickling. Same code path as train.py: no new data, no new numbers.
"""
import json

import pandas as pd

from src import config as C
from src.features import clean
from train import load_data, make_pipeline, models, temporal_split


def build_model():
    metrics = json.loads(C.METRICS_PATH.read_text(encoding="utf-8"))
    name = metrics["selected_model"]
    data = load_data()
    train, _, _ = temporal_split(data)
    pipe = make_pipeline(models()[name], C.NUMERIC).fit(train[C.RAW_FEATURES], train[C.TARGET])
    reference = clean(train)
    return {
        "pipeline": pipe,
        "model_name": name,
        "reference": {**{c: float(reference[c].median()) for c in C.NUMERIC},
                      "Governorate": reference["Governorate"].mode()[0],
                      "Date": pd.to_datetime(train["Date"]).median().strftime("%Y-%m-%d")},
    }
