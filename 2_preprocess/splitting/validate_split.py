"""Validate that train / val / test splits have no overlap and are aligned."""

from pathlib import Path
import pandas as pd

SPLIT_DIR = Path("1_data/splits")


def check_no_overlap(a, b):
    sa = set(zip(a.iloc[:, 0].astype(str), a.iloc[:, 1].astype(str)))
    sb = set(zip(b.iloc[:, 0].astype(str), b.iloc[:, 1].astype(str)))
    return len(sa & sb) == 0, len(sa & sb)


def validate(src_col, tgt_col):
    files = {n: SPLIT_DIR / f"{n}_{src_col}_{tgt_col}.csv"
             for n in ("train", "val", "test")}
    if not all(p.exists() for p in files.values()):
        print(f"missing split files for {src_col}-{tgt_col}")
        return

    dfs = {n: pd.read_csv(p) for n, p in files.items()}

    for name, df in dfs.items():
        if len(df.columns) != 2:
            print(f"{name}: wrong columns → {df.columns.tolist()}")

    ok_tv, n_tv = check_no_overlap(dfs["train"], dfs["val"])
    ok_tt, n_tt = check_no_overlap(dfs["train"], dfs["test"])
    ok_vt, n_vt = check_no_overlap(dfs["val"],   dfs["test"])

    print(f"{src_col}-{tgt_col}:")
    print(f"  train={len(dfs['train']):,}  val={len(dfs['val']):,}  test={len(dfs['test']):,}")
    print(f"  train∩val={n_tv}  train∩test={n_tt}  val∩test={n_vt}")
    print(f"  no overlap: {ok_tv and ok_tt and ok_vt}")


def run():
    validate("om", "en")
    validate("am", "en")
    validate("om", "am")


if __name__ == "__main__":
    run()
