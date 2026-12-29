# 1_data — Data Engineering

Pipeline from raw corpora to cleaned, aligned CSV pairs.

## Sources
- **MT560** (HuggingFace) — Oromo–English 155k, Amharic–English 669k
- **HornMT** — direct Oromo–Amharic news pairs (~2k)

## Scripts
| Script | Purpose |
|---|---|
| `scripts/download.py` | pull MT560 datasets → `raw/om_en.csv`, `raw/am_en.csv` |
| `scripts/make_om_am.py` | align HornMT text files → `raw/om_am.csv` |
| `scripts/split.py` | split cleaned pairs → `splits/` |
| `scripts/validate_data.py` | sanity-check raw CSVs |

## Folders
- `raw/` — downloaded CSVs (not stored in Git; see HF dataset)
- `cleaned/` — after 16-step cleaning (see `2_preprocess/`)
- `splits/` — train / val / test files

## Hosted data
All large files live on **Hugging Face**:
- Dataset: https://huggingface.co/datasets/lwagari/saiko-data

## Results
| Metric | Value |
|---|---|
| Final aligned pairs | **1,652,398** |
| Vocabulary | **50,004** tokens |
| Routing tags | `<2en>` 824,169 · `<2am>` 671,124 · `<2om>` 157,105 |
