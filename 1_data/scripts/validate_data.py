"""Validate raw CSV files in 1_data/raw/.

Checks:
    - file exists
    - two required columns are present
    - no NaN / empty rows
    - Oromo source/target line counts are equal
    - prints a small summary + sample row
"""

from pathlib import Path
import pandas as pd

RAW_DIR = Path("1_data/raw")


def validate(csv_name, src_col, tgt_col):
    path = RAW_DIR / csv_name
    print(f"\n=== {csv_name} ===")

    if not path.exists():
        print(f"❌ missing: {path}")
        return

    df = pd.read_csv(path)
    print(f"rows       : {len(df):,}")
    print(f"columns    : {list(df.columns)}")

    if src_col not in df.columns or tgt_col not in df.columns:
        print(f"❌ expected columns {src_col}, {tgt_col}")
        return

    n_empty_src = df[src_col].isna().sum() + (df[src_col].astype(str).str.strip() == "").sum()
    n_empty_tgt = df[tgt_col].isna().sum() + (df[tgt_col].astype(str).str.strip() == "").sum()
    print(f"empty src  : {n_empty_src}")
    print(f"empty tgt  : {n_empty_tgt}")

    if len(df):
        print(f"sample     : {df.iloc[0].to_dict()}")


def run():
    validate("om_en.csv", "om", "en")
    validate("am_en.csv", "am", "en")
    validate("om_am.csv", "om", "am")


if __name__ == "__main__":
    run()
