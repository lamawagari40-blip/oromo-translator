# Confidence Methodology

Saiko distinguishes between **dictionary match confidence**, **partial dictionary coverage**, and **neural decoding score**. They are not interchangeable.

## 1. Dictionary Exact / Phrase Confidence

- `dictionary_exact` and `dictionary_phrase` return **100.0%**.
- Meaning: the normalized phrase (or article-stripped phrase) exists as a verified key in `hybrid_dict_optimized_large.db` (1.39M+ aligned entries).
- This represents **dictionary hit certainty**, not open-domain translation accuracy.

## 2. Partial Dictionary Confidence (`dictionary_partial`)

Used when the full sentence is not an exact key, but phrase/word chunks are found:

- Function words (`the`, `is`, `in`, `this`, `to`, etc.) are ignored when computing coverage.
- Coverage = `content_hits / content_total`
- Minimum required: **≥ 50% of content words matched** and **≥ 1 content hit**
- Output must pass **target script validation**:
  - `am` target: must contain Ethiopic script and **no Latin letters**
  - `en` / `om` target: must contain **no Ethiopic script**
- Formula:
  ```python
  confidence = min(65.0, 35.0 + coverage * 30.0)
