# Data Pipeline

## Sources

- **MT560 (Hugging Face)** — Oromo–English and Amharic–English parallel corpora
- **HornMT** — direct Oromo–Amharic news pairs
- **English Pivot Synthesis** — shared English sentences used to synthesize Oromo–Amharic pairs

## Stages

```text
1_data/raw/ → 2_preprocess/cleaning/ → 1_data/cleaned/ → 1_data/splits/ → lstm_trilingual_data_clean.pkl
