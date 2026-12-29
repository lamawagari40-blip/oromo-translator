# Data Sources

## MT560 (HuggingFace)
- `michsethowusu/english-oromo_sentence-pairs_mt560`
- `michsethowusu/english-amharic_sentence-pairs_mt560`
- License: CC-BY-4.0 (per dataset card)

## HornMT
- Direct Oromo–Amharic news pairs
- Source: Lesan AI / HornMT repository (Zenodo archive)
- License: CC-BY-4.0

## Synthesis
**English Pivot Strategy**:
- inner-joined Oromo–English and Amharic–English pairs sharing identical English sentence
- produced ~1.6 M synthesized Oromo–Amharic pairs

## Cleaning
- 16-step pipeline (`ftfy` Unicode, regex noise removal, dedupe, length-ratio 0.3–3.0)
- final retained: **1,652,398** aligned pairs
