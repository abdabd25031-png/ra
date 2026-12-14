"""Train, evaluate and save the dust-storm classifier.  Run: python train.py

Each step is a function so notebooks/DustGuard_Model.ipynb runs exactly this code.
"""
import json

import joblib
import numpy as np
import pandas as pd
import sklearn
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, average_precision_score, classification_report,
                             confusion_matrix, f1_score, precision_score, recall_score,
                             roc_auc_score)
from sklearn.model_selection import TimeSeriesSplit, cross_val_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from src import config as C
from src.features import CATEGORICAL, TIME_NUMERIC, CleanAndEngineer, clean

SEED = 42
COMPARED = ["accuracy", "f1", "precision", "recall", "roc_auc"]


def make_pipeline(model, numeric):
    preprocess = ColumnTransformer([
        ("num", Pipeline([("impute", SimpleImputer(strategy="median", add_indicator=True)),
                          ("scale", StandardScaler())]), numeric + TIME_NUMERIC),
        ("cat", Pipeline([("impute", SimpleImputer(strategy="most_frequent")),
                          ("onehot", OneHotEncoder(handle_unknown="ignore"))]), CATEGORICAL),
    ])
    return Pipeline([("features", CleanAndEngineer()), ("preprocess", preprocess), ("model", model)])


def models():
    return {
        "LogisticRegression": LogisticRegression(class_weight="balanced", max_iter=2000),
        "RandomForest": RandomForestClassifier(n_estimators=400, min_samples_leaf=3,
                                               class_weight="balanced", random_state=SEED),
    }


def load_data():
    """Validated training data, deduplicated and sorted by date."""
    raw = pd.read_csv(C.TRAIN_CSV)
    return raw.drop_duplicates().sort_values("Date", kind="stable").reset_index(drop=True)


def temporal_split(data):
    """Last ~20% of the timeline is the holdout; whole dates stay on one side."""
    cutoff = data["Date"].iloc[int(len(data) * 0.8)]
    train, hold = data[data["Date"] < cutoff], data[data["Date"] >= cutoff]
    assert train["Date"].max() < hold["Date"].min()
    assert not set(train["Record_ID"]) & set(hold["Record_ID"])
    return train, hold, cutoff


def evaluate(pipe, X, y):
    proba = pipe.predict_proba(X)[:, 1]
    pred = (proba >= C.DECISION_THRESHOLD).astype(int)
    return {
        "accuracy": accuracy_score(y, pred), "f1": f1_score(y, pred),
        "precision": precision_score(y, pred), "recall": recall_score(y, pred),
        "roc_auc": roc_auc_score(y, proba), "pr_auc": average_precision_score(y, proba),
        "confusion_matrix": confusion_matrix(y, pred).tolist(),
        "classification_report": classification_report(y, pred, output_dict=True),
    }


def always_storm(y):
    """Trivial baseline that predicts "storm" for every record."""
    pred = np.ones(len(y), dtype=int)
    return {"accuracy": accuracy_score(y, pred), "f1": f1_score(y, pred),
            "precision": precision_score(y, pred), "recall": recall_score(y, pred), "roc_auc": 0.5}


def cross_validator():
    return TimeSeriesSplit(n_splits=5)


def train_and_evaluate(model, numeric, train, hold):
    """CV on the training period, then fit on it and score the holdout."""
    pipe = make_pipeline(model, numeric)
    scores = cross_val_score(pipe, train[C.RAW_FEATURES], train[C.TARGET], cv=cross_validator(), scoring="f1")
    pipe.fit(train[C.RAW_FEATURES], train[C.TARGET])
    return {"cv_f1_mean": scores.mean(), "cv_f1_std": scores.std(),
            "holdout": evaluate(pipe, hold[C.RAW_FEATURES], hold[C.TARGET]), "pipeline": pipe}


def train_candidates(train, hold):
    return {name: train_and_evaluate(model, C.NUMERIC, train, hold) for name, model in models().items()}


def select_best(results):
    """Choice uses cross-validation on the training period only, never the holdout."""
    return max(results, key=lambda n: results[n]["cv_f1_mean"])


def ablation_without_pm10(train, hold):
    numeric = [c for c in C.NUMERIC if c != "PM10_ug_m3"]
    result = train_and_evaluate(models()["RandomForest"], numeric, train, hold)
    return {k: v for k, v in result.items() if k != "pipeline"}


def lag_features(df):
    """Past-only lag/rolling features per governorate (shift before rolling)."""
    out = clean(df).sort_values("Date", kind="stable")
    cols = []
    for col in C.NUMERIC:
        group = out.groupby("Governorate")[col]
        out[f"{col}_lag1"] = group.shift(1)
        out[f"{col}_roll3"] = group.transform(lambda s: s.shift(1).rolling(3, min_periods=1).mean())
        cols += [f"{col}_lag1", f"{col}_roll3"]
    return out.sort_index(), cols


class _LagPipelineFeatures(CleanAndEngineer):
    def __init__(self, extra=()):
        self.extra = extra

    def transform(self, X):
        return pd.concat([super().transform(X), X[list(self.extra)]], axis=1)


def lag_check(train):
    """CV F1 with past-only lag features added (training period only)."""
    lagged, cols = lag_features(train)
    pipe = make_pipeline(models()["RandomForest"], C.NUMERIC + cols)
    pipe.set_params(features=_LagPipelineFeatures(extra=tuple(cols)))
    return cross_val_score(pipe, lagged[C.RAW_FEATURES + cols], lagged[C.TARGET],
                           cv=cross_validator(), scoring="f1").mean()


def compute_importance(pipe, hold):
    """Permuting the Date column permutes every time feature derived from it."""
    imp = permutation_importance(pipe, hold[C.RAW_FEATURES], hold[C.TARGET], scoring="f1",
                                 n_repeats=20, random_state=SEED)
    names = [C.TIME_FEATURES_LABEL if f == "Date" else f for f in C.RAW_FEATURES]
    return pd.DataFrame({"feature": names, "importance_mean": imp.importances_mean,
                         "importance_std": imp.importances_std}
                        ).sort_values("importance_mean", ascending=False)


def build_metrics(data, train, hold, cutoff, results, best, without_pm10, cv_lag):
    original_rows = len(pd.read_csv(C.ORIGINAL_TRAIN_CSV))
    return {
        "selected_model": best,
        "selection_rule": "highest mean F1, TimeSeriesSplit(5) on the training period",
        "decision_threshold": C.DECISION_THRESHOLD,
        "sklearn_version": sklearn.__version__,
        "time_features": ["month_sin", "month_cos", "season"],
        "data": {"source": "data/validated", "raw_rows": original_rows,
                 "duplicates_removed": original_rows - len(data),
                 "class_counts": {str(k): int(v) for k, v in data[C.TARGET].value_counts().items()}},
        "split": {"type": "temporal", "cutoff": cutoff,
                  "train": {"rows": len(train), "start": train["Date"].min(), "end": train["Date"].max()},
                  "holdout": {"rows": len(hold), "start": hold["Date"].min(), "end": hold["Date"].max()}},
        "baseline_always_storm": always_storm(hold[C.TARGET]),
        "models": {n: {k: v for k, v in r.items() if k != "pipeline"} for n, r in results.items()},
        "ablation_without_pm10": without_pm10,
        "ablation_lag_features": {"cv_f1_with_lags": cv_lag,
                                  "cv_f1_without_lags": results["RandomForest"]["cv_f1_mean"],
                                  "used": False},
    }


def metric_rows(metrics):
    """Holdout scores of every configuration in one metrics.json."""
    rows = {name: m["holdout"] for name, m in metrics["models"].items()}
    rows["RandomForest_no_PM10"] = metrics["ablation_without_pm10"]["holdout"]
    return rows


def before_after(metrics):
    """Compare with the snapshot taken before the feature change (if present)."""
    if not C.METRICS_BEFORE_PATH.exists():
        return None
    before = metric_rows(json.loads(C.METRICS_BEFORE_PATH.read_text(encoding="utf-8")))
    after = metric_rows(metrics)
    rows = [{"model": name, "metric": m, "before": before[name][m], "after": after[name][m]}
            for name in after for m in COMPARED]
    rows += [{"model": "always_storm", "metric": m, "before": metrics["baseline_always_storm"][m],
              "after": metrics["baseline_always_storm"][m]} for m in COMPARED]
    return pd.DataFrame(rows)


def save_artifacts(best, results, train, hold, importance, metrics):
    pipe = results[best]["pipeline"]
    C.MODEL_PATH.parent.mkdir(exist_ok=True)
    C.METRICS_PATH.parent.mkdir(exist_ok=True)
    reference = clean(train)
    joblib.dump({
        "pipeline": pipe, "model_name": best,
        "reference": {**{c: float(reference[c].median()) for c in C.NUMERIC},
                      "Governorate": reference["Governorate"].mode()[0],
                      "Date": pd.to_datetime(train["Date"]).median().strftime("%Y-%m-%d")},
    }, C.MODEL_PATH)
    pd.DataFrame({"Record_ID": hold["Record_ID"], "Date": hold["Date"],
                  "Governorate": clean(hold)["Governorate"], "actual": hold[C.TARGET],
                  "probability": pipe.predict_proba(hold[C.RAW_FEATURES])[:, 1]}
                 ).to_csv(C.HOLDOUT_PATH, index=False)
    importance.to_csv(C.IMPORTANCE_PATH, index=False)
    C.METRICS_PATH.write_text(json.dumps(metrics, indent=2, ensure_ascii=False), encoding="utf-8")
    table = before_after(metrics)
    if table is not None:
        table.to_csv(C.BEFORE_AFTER_PATH, index=False)


def main():
    data = load_data()
    train, hold, cutoff = temporal_split(data)
    print(f"validated={len(data)} train={len(train)} holdout={len(hold)} cutoff={cutoff}")
    results = train_candidates(train, hold)
    best = select_best(results)
    without_pm10 = ablation_without_pm10(train, hold)
    cv_lag = lag_check(train)
    importance = compute_importance(results[best]["pipeline"], hold)
    metrics = build_metrics(data, train, hold, cutoff, results, best, without_pm10, cv_lag)
    save_artifacts(best, results, train, hold, importance, metrics)

    for name, scores in metric_rows(metrics).items():
        print(f"{name:22s} " + " ".join(f"{m}={scores[m]:.3f}" for m in COMPARED) +
              f" cm={scores['confusion_matrix']}")
    print("cv_f1: " + ", ".join(f"{n}={r['cv_f1_mean']:.3f}" for n, r in results.items()) +
          f", no_PM10={without_pm10['cv_f1_mean']:.3f}, with_lags={cv_lag:.3f}")
    print(f"selected: {best}")
    print(importance.to_string(index=False))


if __name__ == "__main__":
    main()
