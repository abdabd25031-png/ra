"""Rebuild the validated files from the originals and compare with data/validated.

Run: python -m src.make_validated          (check only)
     python -m src.make_validated --write  (overwrite data/validated)
"""
import sys

import pandas as pd

from src import config as C
from src.features import clean


def main():
    for name, target in (("train", C.TRAIN_CSV), ("test", C.TEST_CSV)):
        raw = pd.read_csv(C.ROOT / "data" / "original" / f"iraq_dust_{name}.csv")
        built = clean(raw)
        if name == "train":
            built = built.drop_duplicates()  # test rows are never removed
        built = built.reset_index(drop=True)
        if "--write" in sys.argv:
            target.parent.mkdir(exist_ok=True)
            built.to_csv(target, index=False)
        pd.testing.assert_frame_equal(built, pd.read_csv(target), check_dtype=False)
        print(f"{name}: {len(raw)} -> {len(built)} rows, identical to {target.name}")


if __name__ == "__main__":
    main()
