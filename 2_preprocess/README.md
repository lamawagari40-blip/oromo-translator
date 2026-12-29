# 2_preprocess — Cleaning, Tokenization, Splitting

All preprocessing steps for building the training corpus.

## Structure

| Folder | Purpose |
|---|---|
| `cleaning/` | `normalize.py` · `remove_noise.py` · `deduplicate.py` · `clean.py` |
| `tokenization/` | `special_tokens.py` · `vocabulary.py` · `tokenizer.py` · `build_vocab.py` · `encode.py` · `decode.py` · `padding.py` |
| `splitting/` | `split.py` · `validate_split.py` |
| `configs/` | `preprocessing.yaml` |
| `metadata/` | `vocabulary_stats.json` · `cleaning_report.json` |

## Cleaning pipeline (16-step summary)

1. drop missing rows
2. Unicode repair (`ftfy` + NFC)
3. whitespace collapse (zero-width chars removed)
4. punctuation normalization (`“”` → `""`, `—` → `-`, `…` → `...`)
5. HTML / URL / email / emoji removal
6. control characters stripped
7. deduplication (case-insensitive)
8. empty source / target removal
9. length filter (1–128 words)
10. length-ratio filter (0.3–3.0)
11. language script sanity (Ethiopic vs Latin)
12. duplicate-pair removal after normalization
13. clean re-normalize (post-noise)
14. save cleaned CSV (UTF-8 BOM)
15. cleaning report JSON
16. retention % recorded

## Vocabulary (50,004 tokens)

| Token | ID |
|---|---|
| `<pad>` | 0 |
| `<sos>` | 1 |
| `<eos>` | 2 |
| `<unk>` | 3 |
| `<2om>` | 4 |
| `<2am>` | 5 |
| `<2en>` | 6 |

## Final counts

| Metric | Value |
|---|---|
| Aligned pairs | **1,652,398** |
| Vocab size | **50,004** |
| Routing tags | en 824,169 · am 671,124 · om 157,105 |
| Split | 98% train · 1% val · 1% test (seed 42) |
