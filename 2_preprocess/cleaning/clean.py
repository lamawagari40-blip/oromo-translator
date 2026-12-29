"""Full 16-step style cleaning pipeline for parallel corpora.

Reads   : 1_data/raw/*.csv
Writes  : 1_data/cleaned/*_clean.csv
Report  : 2_preprocess/metadata/cleaning_report.json

Steps:
    normalize → remove_noise → filter empty → deduplicate → length-ratio filter
"""

import json
from pathlib import Path

import pandas as pd

from .normalize import normalize
from .remove_noise import remove_noise
from .deduplicate import deduplicate

RAW_DIR   = Path("1_data/raw")
CLEAN_DIR = Path("1_data/cleaned")
META_DIR  = Path("2_preprocess/metadata")

CLEAN_DIR.mkdir(parents=True, exist_ok=True)
META_DIR.mkdir(parents=True, exist_ok=True)

# Length-ratio thresholds (from training pipeline)
MIN_LEN = 1
MAX_LEN = 128
MIN_RATIO = 0.3
MAX_RATIO = 3.0


def is_valid_pair(src, tgt):
    """Check length bounds and source/target ratio."""
    if not src or not tgt:
        return False
    s, t = src.split(), tgt.split()
    if not (MIN_LEN <= len(s) <= MAX_LEN):
        return False
    if not (MIN_LEN <= len(t) <= MAX_LEN):
        return False
    ratio = len(s) / max(len(t), 1)
    return MIN_RATIO <= ratio <= MAX_RATIO


def clean_text(text):
    """One full per-cell cleanup: normalize then strip noise."""
    text = normalize(text)
    text = remove_noise(text)
    return normalize(text)   # second normalize handles stray spaces left by noise removal


def clean_pair(csv_file, src_col, tgt_col):
    """Clean one CSV file → returns report dict."""
    path = RAW_DIR / csv_file
    if not path.exists():
        print(f"missing: {path}")
        return None

    df = pd.read_csv(path)
    start = len(df)
    print(f"\n{clean_text.__name__} {csv_file} — loaded {start} rows")

    # 1. drop missing / empty
    df = df.dropna(subset=[src_col, tgt_col])
    df = df[df[src_col].astype(str).str.strip() != ""]
    df = df[df[tgt_col].astype(str).str.strip() != ""]
    after_missing = len(df)

    # 2. clean each cell
    df[src_col] = df[src_col].astype(str).map(clean_text)
    df[tgt_col] = df[tgt_col].astype(str).map(clean_text)

    # 3. deduplicate
    df, dup_dropped = deduplicate(df, src_col, tgt_col)

    # 4. length-ratio filter
    before_len = len(df)
    df = df[df.apply(lambda r: is_valid_pair(r[src_col], r[tgt_col]), axis=1)]
    len_dropped = before_len - len(df)

    out = CLEAN_DIR / csv_file.replace(".csv", "_clean.csv")
    df.to_csv(out, index=False, encoding="utf-8-sig")

    report = {
        "file": csv_file,
        "input": start,
        "output": len(df),
        "dropped_missing": start - after_missing,
        "dropped_duplicates": dup_dropped,
        "dropped_length_ratio": len_dropped,
        "retention_pct": round(100 * len(df) / max(start, 1), 2),
    }
    print(f" → saved {out.name}: {len(df)} rows ({report['retention_pct']}%)")
    return report


def run():
    reports = []
    for csv_file, s, t in [
        ("om_en.csv", "om", "en"),
        ("am_en.csv", "am", "en"),
        ("om_am.csv", "om", "am"),
    ]:
        r = clean_pair(csv_file, s, t)
        if r:
            reports.append(r)

    report_path = META_DIR / "cleaning_report.json"
    with open(report_path, "w", encoding="utf-8") as f:
        json.dump(reports, f, indent=2, ensure_ascii=False)
    print(f"\nCleaning report → {report_path}")


if __name__ == "__main__":
    run()
