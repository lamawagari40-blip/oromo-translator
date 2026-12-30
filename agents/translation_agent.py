"""Neural translation agent — calls backend.translate_with_source."""

from backend.translate import translate_with_source


class TranslationAgent:
    def translate(self, model, vocab, text, src, tgt):
        result_text, confidence, source = translate_with_source(
            model=model,
            vocab=vocab,
            sentence=text,
            src_lang=src,
            tgt_lang=tgt,
        )
        return result_text, confidence, source
