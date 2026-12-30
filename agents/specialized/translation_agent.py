"""Neural translation agent — calls the custom PyTorch model."""

from backend.translate import translate


class TranslationAgent:
    def translate(self, model, vocab, text, src, tgt):
        result_text, confidence = translate(
            model=model,
            vocab=vocab,
            sentence=text,
            src_lang=src,
            tgt_lang=tgt,
        )
        return result_text, confidence
