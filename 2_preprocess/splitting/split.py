"""Split cleaned parallel corpora into train / val / test.

Reads:
    1_data/cleaned/*_clean.csv
Writes:
    1_data/splits/{train,val,test}_{src}_{tgt}.csv
"""

from pathlib import Path
import pandas as pd

CLEAN_DIR = Path("1_data/cleaned")
SPLIT_DIR = Path("1_data/splits")
SPLIT_DIR.mkdir(parents=True, exist_ok=True)

TRAIN_RATIO = 0.98
VAL_RATIO   = 0.01
TEST_RATIO  = 0.01
SEED        = 42


def split_one(src_col, tgt_col, files):
    frames = [pd.read_csv(CLEAN_DIR / f) for f in files if (CLEAN_DIR / f).exists()]
    if not frames:
        print("No cleaned files for", src_col, tgt_col)
        return

    df = pd.concat(frames, ignore_index=True)
    df = df.sample(frac=1.0, random_state=SEED).reset_index(drop=True)

    n = len(df)
    n_train = int(n * TRAIN_RATIO)
    n_val   = int(n * VAL_RATIO)

    parts = {
        "train": df.iloc[:n_train],
        "val":   df.iloc[n_train:n_train + n_val],
        "test":  df.iloc[n_train + n_val:],
    }

    for name, part in parts.items():
        out = SPLIT_DIR / f"{name}_{src_col}_{tgt_col}.csv"
        part[[src_col, tgt_col]].to_csv(out, index=False, encoding="utf-8-sig")
        print(f"{name}: {len(part)} → {out}")


def run():
    split_one("om", "en", ["om_en_clean.csv"])
    split_one("am", "en", ["am_en_clean.csv"])
    split_one("om", "am", ["om_am_clean.csv"])


if __name__ == "__main__":
    run()
