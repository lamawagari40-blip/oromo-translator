"""Full cleaning pipeline for parallel corpora.

Reads   : 1_data/raw/*.csv
Writes  : 1_data/cleaned/*_clean.csv
Report  : 2_preprocess/metadata/cleaning_report.json

Steps:
    normalize -> remove_noise -> filter empty -> drop numeric/noisy pairs
    -> deduplicate -> length-ratio filter
"""

import json
import re
from pathlib import Path

import pandas as pd

from .normalize import normalize
from .remove_noise import remove_noise
from .deduplicate import deduplicate

RAW_DIR = Path("1_data/raw")
CLEAN_DIR = Path("1_data/cleaned")
META_DIR = Path("2_preprocess/metadata")

CLEAN_DIR.mkdir(parents=True, exist_ok=True)
META_DIR.mkdir(parents=True, exist_ok=True)

# Length-ratio thresholds
MIN_LEN = 1
MAX_LEN = 128
MIN_RATIO = 0.3
MAX_RATIO = 3.0
MAX_DIGIT_RATIO = 0.15   # drop pairs where >15% of chars are digits


def digit_ratio(text):
    if not text:
        return 1.0
    digits = sum(ch.isdigit() for ch in text)
    return digits / max(len(text), 1)


def is_valid_pair(src, tgt):
    if not src or not tgt:
        return False

    if digit_ratio(src) > MAX_DIGIT_RATIO:
        return False
    if digit_ratio(tgt) > MAX_DIGIT_RATIO:
        return False

    s, t = src.split(), tgt.split()
    if not (MIN_LEN <= len(s) <= MAX_LEN):
        return False
    if not (MIN_LEN <= len(t) <= MAX_LEN):
        return False

    ratio = len(s) / max(len(t), 1)
    return MIN_RATIO <= ratio <= MAX_RATIO


def clean_text(text):
    text = normalize(text)
    text = remove_noise(text)
    return normalize(text)


def clean_pair(csv_file, src_col, tgt_col):
    path = RAW_DIR / csv_file
    if not path.exists():
        print(f"missing: {path}")
        return None

    df = pd.read_csv(path)
    start = len(df)
    print(f"\n{csv_file} — loaded {start} rows")

    # 1. drop missing / empty
    df = df.dropna(subset=[src_col, tgt_col])
    df = df[df[src_col].astype(str).str.strip() != ""]
    df = df[df[tgt_col].astype(str).str.strip() != ""]
    after_missing = len(df)

    # 2. clean each cell
    df[src_col] = df[src_col].astype(str).map(clean_text)
    df[tgt_col] = df[tgt_col].astype(str).map(clean_text)

    # 3. drop rows emptied by cleaning
    df = df[df[src_col].str.strip() != ""]
    df = df[df[tgt_col].str.strip() != ""]

    # 4. deduplicate
    df, dup_dropped = deduplicate(df, src_col, tgt_col)

    # 5. length + digit ratio filter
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
        "dropped_length_or_digits": len_dropped,
        "retention_pct": round(100 * len(df) / max(start, 1), 2),
    }
    print(f" -> saved {out.name}: {len(df)} rows ({report['retention_pct']}%)")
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
    print(f"\nCleaning report -> {report_path}")


if __name__ == "__main__":
    run()
