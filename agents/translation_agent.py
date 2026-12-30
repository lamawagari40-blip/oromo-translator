"""Neural translation agent — calls backend.translate_with_metadata."""

from backend.translate import translate_with_metadata


class TranslationAgent:
    def translate(self, model, vocab, text, src, tgt):
        result_text, confidence, source, meta = translate_with_metadata(
            model=model,
            vocab=vocab,
            sentence=text,
            src_lang=src,
            tgt_lang=tgt,
        )
        return result_text, confidence, source, meta
