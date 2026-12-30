from .language_detection_agent import LanguageDetectionAgent
from .dictionary_agent import DictionaryAgent
from .translation_agent import TranslationAgent
from .quality_agent import QualityAgent


class TranslationOrchestrator:
    def __init__(self):
        self.detector = LanguageDetectionAgent()
        self.dictionary = DictionaryAgent()
        self.translator = TranslationAgent()
        self.quality = QualityAgent()

    def run(self, model, vocab, text, src=None, tgt="en"):
        if src is None or src == "auto":
            src = self.detector.detect(text)

        direct = self.dictionary.translate(text, src, tgt)
        if direct:
            return {
                "text": direct,
                "confidence": 100.0,
                "source": "dictionary",
                "ok": True,
                "reason": "OK",
                "src": src,
                "tgt": tgt,
            }

        translated, confidence, source = self.translator.translate(
            model=model,
            vocab=vocab,
            text=text,
            src=src,
            tgt=tgt,
        )

        ok, reason = self.quality.check(text, translated, confidence)

        return {
            "text": translated,
            "confidence": confidence,
            "source": source,
            "ok": ok,
            "reason": reason,
            "src": src,
            "tgt": tgt,
        }
