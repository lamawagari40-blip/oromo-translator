"""Tests for the multi-agent layer."""

from agents.specialized.language_detection_agent import LanguageDetectionAgent
from agents.specialized.evaluation_agent import EvaluationAgent
from agents.specialized.language_tutor_agent import LanguageTutorAgent


def test_detection_returns_valid_lang():
    detector = LanguageDetectionAgent()
    lang = detector.detect("Baga nagaan dhuftan")
    assert lang in ("om", "am", "en")


def test_evaluation_agent_exact_match():
    ev = EvaluationAgent()
    assert ev.exact_match("Hello", "hello") == 1.0
    assert ev.exact_match("Hello", "World") == 0.0


def test_language_tutor_has_tips():
    tutor = LanguageTutorAgent()
    assert "Akkam" in tutor.tip("om")
    assert "ሰላም" in tutor.tip("am")
