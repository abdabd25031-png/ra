"""Prediction with local explanations.  Run: python -m src.predict"""
import joblib
import pandas as pd
from sklearn.base import clone

from src import config as C
from src.features import clean, normalize_governorate


def load_model():
    return joblib.load(C.MODEL_PATH)


def risk_level(probability):
    return next(label for upper, label in C.RISK_LEVELS if probability < upper)


def predict(input_dict, model=None, top_k=5):
    """input_dict holds the raw features; a missing or None value is imputed by the pipeline."""
    model = model or load_model()
    row = {f: input_dict.get(f) for f in C.RAW_FEATURES}
    # One row for the input, then one per feature replaced by its training median/mode.
    variants = [row] + [{**row, f: model["reference"][f]} for f in C.RAW_FEATURES]
    probs = model["pipeline"].predict_proba(pd.DataFrame(variants))[:, 1]
    p = float(probs[0])
    cleaned = clean(pd.DataFrame([row])).iloc[0]
    factors = []
    for f, p_reference in zip(C.RAW_FEATURES, probs[1:]):
        effect = p - float(p_reference)
        if abs(effect) < 1e-9:
            continue
        value = cleaned[f]
        factors.append({"feature": f, "value": None if pd.isna(value) else value,
                        "reference": model["reference"][f], "effect": effect,
                        "direction": "يرفع الخطر" if effect > 0 else "يخفض الخطر"})
    factors.sort(key=lambda x: -abs(x["effect"]))
    invalid = [f for f in C.NUMERIC if pd.isna(cleaned[f])]
    return {"probability": p, "class": int(p >= C.DECISION_THRESHOLD), "risk": risk_level(p),
            "factors": factors[:top_k], "imputed": invalid,
            "governorate": normalize_governorate(row["Governorate"])}


def make_submission():
    """Refit the selected configuration on all labelled rows, then score the competition test file."""
    train = pd.read_csv(C.TRAIN_CSV).drop_duplicates()
    test = pd.read_csv(C.TEST_CSV)
    pipe = clone(load_model()["pipeline"]).fit(train[C.RAW_FEATURES], train[C.TARGET])
    proba = pipe.predict_proba(test[C.RAW_FEATURES])[:, 1]
    out = pd.DataFrame({"Record_ID": test["Record_ID"],
                        C.TARGET: (proba >= C.DECISION_THRESHOLD).astype(int)})
    for name in ("predictions.csv", "submission_track1.csv"):
        out.to_csv(C.ROOT / name, index=False)
    return out


def main():
    model = load_model()
    hold = pd.read_csv(C.HOLDOUT_PATH)
    rows = pd.read_csv(C.TRAIN_CSV).drop_duplicates().set_index("Record_ID")
    # Three real holdout rows: most confident negative, the closest to 0.5, most confident positive.
    ids = [hold.loc[hold.probability.idxmin(), "Record_ID"],
           hold.loc[(hold.probability - 0.5).abs().idxmin(), "Record_ID"],
           hold.loc[hold.probability.idxmax(), "Record_ID"]]
    for record_id in ids:
        row = rows.loc[record_id]
        result = predict(row.to_dict(), model)
        print(f"{record_id} {row['Date']} {result['governorate']} actual={int(row[C.TARGET])} "
              f"p={result['probability']:.3f} class={result['class']} risk={result['risk']} "
              f"PM10={row['PM10_ug_m3']}")
        for f in result["factors"]:
            print(f"    {f['feature']}={f['value']} effect={f['effect']:+.3f} {f['direction']}")
    out = make_submission()
    print(f"submission rows={len(out)} counts={out[C.TARGET].value_counts().to_dict()}")
    print((C.ROOT / "predictions.csv").read_text().splitlines()[:6])


if __name__ == "__main__":
    main()
