"""Unified predict — dictionary first, neural fallback second."""

from .dictionary import lookup
from .inference import neural_translate


def predict(sentence, src_lang, tgt_lang, model=None, vocab=None):
    """Return (text, confidence, source)."""
    hit, conf = lookup(sentence, src_lang, tgt_lang)
    if hit is not None:
        return hit, conf, "dictionary"

    result, conf = neural_translate(
        sentence, src_lang, tgt_lang, model=model, vocab=vocab
    )
    return result, conf, "neural"
