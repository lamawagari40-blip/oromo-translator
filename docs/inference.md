# Inference

Inference is dictionary-first with neural fallback.

## Lookup Order

1. **Normalize** input (lowercase, strip punctuation, collapse spaces)
2. **Dictionary exact match** → 100.0% confidence
3. **Dictionary article-stripped match** → 100.0%
4. **Fuzzy Oromo greeting rule** → 100.0%
5. **Neural fallback**:
   - reverse source words
   - prepend `<2xx>` target language tag
   - encode → decoder loop (max 20 steps)
   - repetition penalty
   - script-banning mask (block wrong alphabet)
   - garbage guards
6. Detokenize and fix punctuation spacing

## Serving Modules

- `5_serve/predict.py`
- `5_serve/inference.py`
- `5_serve/dictionary.py`
- `5_serve/language_router.py`
- `5_serve/postprocess.py`
- `5_serve/response.py`

## Live Backend

- `backend/loaders.py` loads the model + vocab from Hugging Face
- `backend/translate.py` implements the actual pipeline
