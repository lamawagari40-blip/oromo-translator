"""Create aligned pairs from HornMT text files.

Reads:
    orm.txt   (Afaan Oromoo)
    amh.txt   (Amharic)
    eng.txt   (English — optional)

If eng.txt exists and line counts match:
    → writes trilingual  om_am_en.csv
    → also writes bilingual pair CSVs: om_am.csv, om_en.csv, am_en.csv
      (for the existing cleaning pipeline)

If eng.txt is missing or line counts mismatch:
    → falls back to bilingual om_am.csv only
"""

from pathlib import Path
import pandas as pd

# Search common HornMT locations (project-relative or Colab)
CANDIDATE_DIRS = [
    Path("1_data/HornMT/data"),
    Path("HornMT/data"),
    Path("/content/HornMT/data"),
]

RAW_DIR = Path("1_data/raw")


def find_hornmt_dir():
    for d in CANDIDATE_DIRS:
        if d.exists():
            return d
    return CANDIDATE_DIRS[0]


def _read_lines(path):
    return [line.strip() for line in open(path, encoding="utf-8")]


def create_trilingual():
    HORNMT_DIR = find_hornmt_dir()
    RAW_DIR.mkdir(parents=True, exist_ok=True)

    om_file = HORNMT_DIR / "orm.txt"
    am_file = HORNMT_DIR / "amh.txt"
    en_file = HORNMT_DIR / "eng.txt"

    if not om_file.exists() or not am_file.exists():
        print(f"Error: orm.txt / amh.txt not found in {HORNMT_DIR}")
        return

    om_lines = _read_lines(om_file)
    am_lines = _read_lines(am_file)

    if len(om_lines) != len(am_lines):
        print(f"Error: line mismatch Oromo={len(om_lines)} Amharic={len(am_lines)}")
        return

    # ----- 3-language case -----
    if en_file.exists():
        en_lines = _read_lines(en_file)
        if len(om_lines) == len(am_lines) == len(en_lines):
            df3 = pd.DataFrame({"om": om_lines, "am": am_lines, "en": en_lines})
            df3 = df3.dropna().drop_duplicates()
            out3 = RAW_DIR / "om_am_en.csv"
            df3.to_csv(out3, index=False, encoding="utf-8-sig")
            print(f"Saved trilingual {out3} with {len(df3):,} rows")

            # Also provide pair CSVs for the existing cleaning pipeline
            df3[["om", "am"]].drop_duplicates().to_csv(
                RAW_DIR / "om_am.csv", index=False, encoding="utf-8-sig"
            )
            df3[["om", "en"]].drop_duplicates().to_csv(
                RAW_DIR / "om_en.csv", index=False, encoding="utf-8-sig"
            )
            df3[["am", "en"]].drop_duplicates().to_csv(
                RAW_DIR / "am_en.csv", index=False, encoding="utf-8-sig"
            )
            print("Also saved pair CSVs: om_am.csv, om_en.csv, am_en.csv")
            return
        else:
            print(
                f"eng.txt line count mismatch "
                f"(om={len(om_lines)}, am={len(am_lines)}, en={len(en_lines)}) "
                "→ falling back to om–am only"
            )

    # ----- 2-language fallback -----
    df2 = pd.DataFrame({"om": om_lines, "am": am_lines}).dropna().drop_duplicates()
    out2 = RAW_DIR / "om_am.csv"
    df2.to_csv(out2, index=False, encoding="utf-8-sig")
    print(f"Saved bilingual {out2} with {len(df2):,} rows")


if __name__ == "__main__":
    create_trilingual()
