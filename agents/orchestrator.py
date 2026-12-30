"""Orchestrator — coordinates language detection, dictionary, neural fallback, and quality checks."""

import time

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
        t0 = time.perf_counter()

        # 1. Auto language detection
        if src is None or src == "auto":
            src = self.detector.detect(text)

        # 2. Fast dictionary agent check
        direct = self.dictionary.translate(text, src, tgt)
        if direct:
            elapsed_ms = round((time.perf_counter() - t0) * 1000, 2)
            return {
                "text": str(direct),
                "confidence": 100.0,
                "source": "dictionary_exact",
                "ok": True,
                "reason": "OK",
                "src": src,
                "tgt": tgt,
                "meta": {
                    "direction": f"{src}->{tgt}",
                    "engine": "dictionary",
                    "dictionary_match": True,
                    "model_invoked": False,
                    "inference_ms": elapsed_ms,
                },
            }

        # 3. Full backend pipeline (phrase / partial dict / neural fallback + metadata)
        translated, confidence, source, meta = self.translator.translate(
            model=model,
            vocab=vocab,
            text=text,
            src=src,
            tgt=tgt,
        )

        # 4. Quality check
        ok, reason = self.quality.check(text, translated, confidence)

        if source == "failed":
            ok = False
            if not reason or reason == "OK":
                reason = "Neural generation failed"

        return {
            "text": translated,
            "confidence": confidence,
            "source": source,
            "ok": ok,
            "reason": reason,
            "src": src,
            "tgt": tgt,
            "meta": meta,
        }
