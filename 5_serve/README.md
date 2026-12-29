# 5_serve — Serving Package

Modular inference layer for the Saiko translator.

## Files

| File | Purpose |
|---|---|
| `predict.py` | unified entry — dictionary → neural fallback |
| `inference.py` | neural fallback (reverse + `<2xx>` tag → encode → decode) |
| `dictionary.py` | 42,739-entry canonical dictionary lookup (3 tries) |
| `language_router.py` | language codes ↔ routing tags, supported directions |
| `postprocess.py` | detokenize, spacing fix, garbage guards, confidence |
| `response.py` | `TranslationResponse` dataclass (for API / UI) |
| `configs/serving.yaml` | serving configuration |

## Lookup order

1. Dictionary **exact** match → 100 %
2. Dictionary **article-stripped** → 100 %
3. Dictionary **fuzzy Oromo greeting** → 100 %
4. Neural fallback → honest ~16–32 % confidence

## Predict flow

```python
from 5_serve.predict import predict
result, conf, source = predict("Akkam", "om", "en")
# → ("How are you?", 100.0, "dictionary")
