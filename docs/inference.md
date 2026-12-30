# Inference

Inference is **dictionary-first** with a guarded **neural fallback**.

## Lookup Order

1. **Normalize input** (lowercase, strip punctuation, collapse spaces)
2. **Dictionary Try 1 — exact match** → 100.0% confidence
3. **Dictionary Try 2 — article-stripped (`a/an/the`)** → 100.0%
4. **Dictionary Try 3 — fuzzy Oromo greeting rule** → 100.0%
5. **Neural fallback** (`backend.translate.translate`):
   - reverse cleaned source words
   - prepend `<2xx>` target language tag
   - encode → decoder loop (max 20 steps)
   - protect special tokens (`<sos>`, `<eos>`, `<pad>`, `<unk>`, `<2om>`, `<2am>`, `<2en>`)
   - ban `<unk>` generation
   - script-banning mask (Ethiopic vs Latin)
   - block common English words when target is `om`
   - gentle repetition penalty (`-0.5`)
   - repeated bigram blocking (prevents loops like `ሰው ሰው`)
6. Detokenize and fix punctuation spacing
7. Apply garbage guards (empty output / repeated punctuation)

## Dictionary Layer

- **505,653 aligned entries** in SQLite (`hybrid_dict_million.db`, ~147 MB) on Hugging Face
- Loaded lazily via `SQLiteDict` in `backend/loaders.py`
- Covers 6 directions: `om|en`, `en|om`, `am|en`, `en|am`, `om|am`, `am|om`
- Falls back to `hybrid_dict_optimized.json` (42,739 entries) if SQLite DB is unavailable

## Output Fields

The orchestrator returns:

- `text` — translated text
- `confidence` — 0–100 percentage
- `source` — `"dictionary"` or `"neural"`
- `src` / `tgt` — resolved language codes
- `ok` / `reason` — QualityAgent check result

## Serving Modules

- `backend/loaders.py` — model, vocab, SQLite dictionary
- `backend/translate.py` — live inference pipeline
- `agents/orchestrator.py` — multi-agent routing
- `5_serve/` — standalone serving mirror (`predict.py`, `inference.py`, `dictionary.py`, `language_router.py`, `postprocess.py`, `response.py`)
