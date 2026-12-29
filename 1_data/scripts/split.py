"""Split cleaned parallel data into train / val / test sets.

Reads:
    1_data/cleaned/*_clean.csv
Writes:
    1_data/splits/{train,val,test}.{om,am,en}
"""

from pathlib import Path
import pandas as pd

CLEAN_DIR  = Path("1_data/cleaned")
SPLIT_DIR  = Path("1_data/splits")
SPLIT_DIR.mkdir(parents=True, exist_ok=True)

TRAIN_RATIO = 0.98
VAL_RATIO   = 0.01
TEST_RATIO  = 0.01
SEED        = 42


def split_file(src_col, tgt_col, files):
    frames = []
    for f in files:
        p = CLEAN_DIR / f
        if p.exists():
            frames.append(pd.read_csv(p))
    if not frames:
        print("No cleaned files found.")
        return

    df = pd.concat(frames, ignore_index=True)
    df = df.sample(frac=1.0, random_state=SEED).reset_index(drop=True)

    n = len(df)
    n_train = int(n * TRAIN_RATIO)
    n_val   = int(n * VAL_RATIO)

    train = df.iloc[:n_train]
    val   = df.iloc[n_train:n_train + n_val]
    test  = df.iloc[n_train + n_val:]

    for name, part in (("train", train), ("val", val), ("test", test)):
        part[[src_col, tgt_col]].to_csv(
            SPLIT_DIR / f"{name}_{src_col}_{tgt_col}.csv",
            index=False, encoding="utf-8-sig",
        )
        print(f"{name}: {len(part)} rows")


def run():
    split_file("om", "en", ["om_en_clean.csv"])
    split_file("am", "en", ["am_en_clean.csv"])
    split_file("om", "am", ["om_am_clean.csv"])


if __name__ == "__main__":
    run()
