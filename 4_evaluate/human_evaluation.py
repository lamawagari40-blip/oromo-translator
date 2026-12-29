"""Build a human-evaluation CSV for native-speaker rating.

Output:
    4_evaluate/results/human_eval_sheet.csv

Columns:
    id, direction, source, reference, model_output, confidence,
    adequacy_1_5, fluency_1_5, notes
"""

import csv
from pathlib import Path

RESULTS_DIR = Path("4_evaluate/results")
RESULTS_DIR.mkdir(parents=True, exist_ok=True)


def build_sheet(rows, out_name="human_eval_sheet.csv"):
    """rows : list of dicts with keys:
        direction, source, reference, model_output, confidence
    """
    fieldnames = [
        "id", "direction", "source", "reference",
        "model_output", "confidence",
        "adequacy_1_5", "fluency_1_5", "notes",
    ]

    out_path = RESULTS_DIR / out_name
    with open(out_path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames)
        w.writeheader()
        for i, r in enumerate(rows, start=1):
            w.writerow({
                "id": i,
                "direction": r.get("direction", ""),
                "source": r.get("source", ""),
                "reference": r.get("reference", ""),
                "model_output": r.get("model_output", ""),
                "confidence": r.get("confidence", ""),
                "adequacy_1_5": "",
                "fluency_1_5": "",
                "notes": "",
            })
    print(f"human-eval sheet → {out_path} ({len(rows)} rows)")
    return out_path


def summarize_ratings(csv_path=RESULTS_DIR / "human_eval_sheet.csv"):
    """Read the filled sheet and compute mean ± SD per column."""
    import statistics as st
    from collections import defaultdict

    rows = list(csv.DictReader(open(csv_path, encoding="utf-8")))
    per_dir = defaultdict(list)

    for col in ("adequacy_1_5", "fluency_1_5"):
        vals = [float(r[col]) for r in rows if r[col].strip()]
        if vals:
            print(f"{col}: n={len(vals)} mean={st.mean(vals):.2f} sd={st.stdev(vals) if len(vals)>1 else 0:.2f}")

    for r in rows:
        if r["adequacy_1_5"].strip() and r["fluency_1_5"].strip():
            per_dir[r["direction"]].append(
                (float(r["adequacy_1_5"]), float(r["fluency_1_5"]))
            )

    for d, v in per_dir.items():
        print(d,
              "adeq", round(st.mean([x[0] for x in v]), 2),
              "flu",  round(st.mean([x[1] for x in v]), 2),
              "n", len(v))


if __name__ == "__main__":
    # Example rows
    demo_rows = [
        {"direction": "om|en", "source": "Haadha koo nan jaaladha.",
         "reference": "I love my mother", "model_output": "I love my mother",
         "confidence": 100.0},
        {"direction": "en|am", "source": "Welcome to our meeting",
         "reference": "እንኳን ወደ ስብሰባችን በደህና መጡ",
         "model_output": "እንኳን ወደ ስብሰባችን በደህና መጡ",
         "confidence": 100.0},
    ]
    p = build_sheet(demo_rows)
    print("saved:", p)
