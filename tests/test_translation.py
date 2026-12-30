"""Tests for the translation layer and agents."""

from agents.specialized.language_detection_agent import LanguageDetectionAgent


def test_language_detection_amharic():
    detector = LanguageDetectionAgent()
    assert detector.detect("እንዴት ነው?") == "am"


def test_language_detection_oromo():
    detector = LanguageDetectionAgent()
    assert detector.detect("akkam nagumaa") == "om"


def test_language_detection_english():
    detector = LanguageDetectionAgent()
    assert detector.detect("How are you today?") == "en"


def test_quality_agent_rejects_empty():
    from agents.specialized.quality_agent import QualityAgent
    qa = QualityAgent()
    ok, reason = qa.check("source", "", confidence=100.0)
    assert ok is False
    assert "Empty" in reason
