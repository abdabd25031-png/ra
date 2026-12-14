"""Write Min-Max normalized copies of the validated files.  Run: python -m src.normalize

Minimum and maximum come from the training period only (dates before the holdout cutoff),
so later rows may fall slightly outside 0..1. Missing values stay missing.
"""
import json

import pandas as pd
from sklearn.preprocessing import MinMaxScaler

from src import config as C


def main():
    cutoff = json.loads(C.METRICS_PATH.read_text(encoding="utf-8"))["split"]["cutoff"]
    train = pd.read_csv(C.TRAIN_CSV)
    test = pd.read_csv(C.TEST_CSV)
    scaler = MinMaxScaler().fit(train.loc[train["Date"] < cutoff, C.NUMERIC])
    out_dir = C.ROOT / "data" / "normalized"
    out_dir.mkdir(exist_ok=True)
    for name, frame in (("train", train), ("test", test)):
        out = frame.copy()
        out[C.NUMERIC] = scaler.transform(frame[C.NUMERIC])
        out.to_csv(out_dir / f"iraq_dust_{name}_normalized.csv", index=False)
        print(f"\n{name}: {out.shape}\n", out[C.NUMERIC].agg(["min", "max", "count"]).T.round(3).to_string())
    limits = pd.DataFrame({"column": C.NUMERIC, "train_min": scaler.data_min_, "train_max": scaler.data_max_})
    limits.to_csv(out_dir / "minmax_limits.csv", index=False)
    print("\n" + limits.to_string(index=False))


if __name__ == "__main__":
    main()
