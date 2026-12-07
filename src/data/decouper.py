"""Step 03.3: split 60 / 20 / 20 (train / validation / test), BEFORE any learning [Ch01][Ch02].

Input : data/clean/voitures_2026_final.csv  (7,900 ads, from 03.2.3)
Output: data/clean/split/train.csv         60%  fit the parameters (and every preprocessing step)
        data/clean/split/validation.csv    20%  compare and tune the models
        data/clean/split/test.csv          20%  scored ONCE, at the very end (Step 05)

Same code as the course: test_size=0.2, then test_size=0.25 on the remaining 80%
(0.25 x 0.8 = 0.2), with a fixed random_state so the split is reproducible.
Zayani 2024 is not split: it is only used to measure the drift (H6).

The test file is only written here: its prices are not looked at before Step 05.

Run from the repo root:  python src/data/decouper.py
"""
from pathlib import Path

import pandas as pd
from sklearn.model_selection import train_test_split

SOURCE = Path("data/clean/voitures_2026_final.csv")
OUT = Path("data/clean/split")
RANDOM_STATE = 0          # same seed as the course code

def main():
    df = pd.read_csv(SOURCE, encoding="utf-8-sig")

    # 1) 20% test, put aside
    entrainement, test = train_test_split(df, test_size=0.2, random_state=RANDOM_STATE)
    # 2) 25% of the remaining 80% = 20% of the total for validation
    train, validation = train_test_split(entrainement, test_size=0.25, random_state=RANDOM_STATE)

    # checks: sizes add up, no ad in two sets
    assert len(train) + len(validation) + len(test) == len(df)
    ids = [set(train["id"]), set(validation["id"]), set(test["id"])]
    assert not (ids[0] & ids[1] or ids[0] & ids[2] or ids[1] & ids[2])

    OUT.mkdir(parents=True, exist_ok=True)
    for nom, d in [("train", train), ("validation", validation), ("test", test)]:
        d.sort_values("id").to_csv(OUT / f"{nom}.csv", index=False, encoding="utf-8-sig")

    n = len(df)
    print(f"total: {n} ads")
    for nom, d in [("train", train), ("validation", validation), ("test", test)]:
        part = d["source"].value_counts(normalize=True).round(3).to_dict()
        print(f"{nom:10} {len(d):5} rows ({len(d) / n:.1%})   source: {part}")
    print("no ad appears in two sets: OK")


if __name__ == "__main__":
    main()
