"""Deduplication — remove duplicate parallel pairs.

Uses normalized (lowercase, stripped) text as the key.
"""

import pandas as pd


def deduplicate(df, src_col, tgt_col):
    """Remove duplicate (src, tgt) pairs after normalization.

    Args:
        df       : pandas DataFrame
        src_col  : source column name
        tgt_col  : target column name

    Returns:
        (clean_df, n_removed)
    """
    before = len(df)

    key = (
        df[src_col].astype(str).str.lower().str.strip()
        + "||"
        + df[tgt_col].astype(str).str.lower().str.strip()
    )

    clean_df = df.loc[~key.duplicated()].reset_index(drop=True)
    removed = before - len(clean_df)
    return clean_df, removed


if __name__ == "__main__":
    df = pd.DataFrame({
        "om":  ["Baga nagaan dhuftan", "baga nagaan dhuftan", "Akkam"],
        "en":  ["Welcome",              "Welcome",              "How are you?"],
    })
    clean, n = deduplicate(df, "om", "en")
    print(f"removed {n} duplicates → {len(clean)} rows left")
    print(clean)
