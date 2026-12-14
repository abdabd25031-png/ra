"""Train, evaluate and save the dust-storm classifier.  Run: python train.py"""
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
from src.features import CleanAndEngineer, clean

SEED = 42
CALENDAR = ["month", "day_of_year"]
CATEGORICAL = ["Governorate", "season"]


def make_pipeline(model, numeric):
    preprocess = ColumnTransformer([
        ("num", Pipeline([("impute", SimpleImputer(strategy="median", add_indicator=True)),
                          ("scale", StandardScaler())]), numeric + CALENDAR),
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


def main():
    raw = pd.read_csv(C.TRAIN_CSV)
    original_rows = len(pd.read_csv(C.ORIGINAL_TRAIN_CSV))
    data = raw.drop_duplicates().sort_values("Date", kind="stable").reset_index(drop=True)
    cutoff = data["Date"].iloc[int(len(data) * 0.8)]
    train, hold = data[data["Date"] < cutoff], data[data["Date"] >= cutoff]
    assert train["Date"].max() < hold["Date"].min()
    assert not set(train["Record_ID"]) & set(hold["Record_ID"])
    Xtr, ytr, Xte, yte = train[C.RAW_FEATURES], train[C.TARGET], hold[C.RAW_FEATURES], hold[C.TARGET]
    print(f"original_rows={original_rows} validated={len(data)} train={len(train)} holdout={len(hold)} cutoff={cutoff}")

    cv = TimeSeriesSplit(n_splits=5)
    results = {}
    for name, model in models().items():
        pipe = make_pipeline(model, C.NUMERIC)
        scores = cross_val_score(pipe, Xtr, ytr, cv=cv, scoring="f1")
        pipe.fit(Xtr, ytr)
        results[name] = {"cv_f1_mean": scores.mean(), "cv_f1_std": scores.std(),
                         "holdout": evaluate(pipe, Xte, yte), "pipeline": pipe}

    # Choice uses cross-validation on the training period only, never the holdout.
    best = max(results, key=lambda n: results[n]["cv_f1_mean"])
    chosen = results[best]["pipeline"]

    # Ablation 1: without PM10 (the target is separable by PM10 alone).
    no_pm = [c for c in C.NUMERIC if c != "PM10_ug_m3"]
    pipe = make_pipeline(models()["RandomForest"], no_pm)
    cv_no_pm = cross_val_score(pipe, Xtr, ytr, cv=cv, scoring="f1").mean()
    pipe.fit(Xtr, ytr)
    without_pm10 = {"cv_f1_mean": cv_no_pm, "holdout": evaluate(pipe, Xte, yte)}

    # Ablation 2: do past-only lag features help? (CV on training period only)
    lagged, lag_cols = lag_features(train)
    lag_pipe = make_pipeline(models()["RandomForest"], C.NUMERIC + lag_cols)
    lag_pipe.set_params(features=_LagPipelineFeatures(extra=tuple(lag_cols)))
    cv_lag = cross_val_score(lag_pipe, lagged[C.RAW_FEATURES + lag_cols], lagged[C.TARGET],
                             cv=cv, scoring="f1").mean()

    imp = permutation_importance(chosen, Xte, yte, scoring="f1", n_repeats=20, random_state=SEED)
    importance = pd.DataFrame({"feature": C.RAW_FEATURES, "importance_mean": imp.importances_mean,
                               "importance_std": imp.importances_std}
                              ).sort_values("importance_mean", ascending=False)

    C.MODEL_PATH.parent.mkdir(exist_ok=True)
    C.METRICS_PATH.parent.mkdir(exist_ok=True)
    reference = clean(train)
    joblib.dump({
        "pipeline": chosen, "model_name": best,
        "reference": {**{c: float(reference[c].median()) for c in C.NUMERIC},
                      "Governorate": reference["Governorate"].mode()[0],
                      "Date": pd.to_datetime(train["Date"]).median().strftime("%Y-%m-%d")},
    }, C.MODEL_PATH)

    proba = chosen.predict_proba(Xte)[:, 1]
    pd.DataFrame({"Record_ID": hold["Record_ID"], "Date": hold["Date"],
                  "Governorate": clean(hold)["Governorate"], "actual": yte,
                  "probability": proba}).to_csv(C.HOLDOUT_PATH, index=False)
    importance.to_csv(C.IMPORTANCE_PATH, index=False)

    metrics = {
        "selected_model": best,
        "selection_rule": "highest mean F1, TimeSeriesSplit(5) on the training period",
        "decision_threshold": C.DECISION_THRESHOLD,
        "sklearn_version": sklearn.__version__,
        "data": {"source": "data/validated", "raw_rows": original_rows,
                 "duplicates_removed": original_rows - len(data),
                 "class_counts": {str(k): int(v) for k, v in data[C.TARGET].value_counts().items()}},
        "split": {"type": "temporal", "cutoff": cutoff,
                  "train": {"rows": len(train), "start": train["Date"].min(), "end": train["Date"].max()},
                  "holdout": {"rows": len(hold), "start": hold["Date"].min(), "end": hold["Date"].max()}},
        "models": {n: {k: v for k, v in r.items() if k != "pipeline"} for n, r in results.items()},
        "ablation_without_pm10": without_pm10,
        "ablation_lag_features": {"cv_f1_with_lags": cv_lag,
                                  "cv_f1_without_lags": results["RandomForest"]["cv_f1_mean"],
                                  "used": False},
    }
    C.METRICS_PATH.write_text(json.dumps(metrics, indent=2, ensure_ascii=False), encoding="utf-8")

    cols = ["accuracy", "f1", "precision", "recall", "roc_auc", "pr_auc"]
    for name, r in list(results.items()) + [("RandomForest_no_PM10", without_pm10)]:
        print(f"{name:22s} cv_f1={r['cv_f1_mean']:.3f} " +
              " ".join(f"{m}={r['holdout'][m]:.3f}" for m in cols) +
              f" cm={r['holdout']['confusion_matrix']}")
    print(f"lag check: cv_f1 with={cv_lag:.3f} without={results['RandomForest']['cv_f1_mean']:.3f}")
    print(f"selected: {best}")
    print(importance.to_string(index=False))


if __name__ == "__main__":
    main()
