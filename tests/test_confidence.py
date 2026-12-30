"""Tests for confidence scoring, script validation, and QualityAgent thresholds."""

import sys
from pathlib import Path
from unittest.mock import patch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))


def test_target_script_validation_amharic():
    from backend.translate import _target_script_valid

    assert _target_script_valid("ሰላም ነው", "am") is True
    # Latin letters inside Amharic output should fail
    assert _target_script_valid("ሰላም completely ነው", "am") is False
    assert _target_script_valid("hello", "am") is False


def test_target_script_validation_latin():
    from backend.translate import _target_script_valid

    assert _target_script_valid("I drink water", "en") is True
    assert _target_script_valid("Ani bishaan nan dhuga", "om") is True
    # Ethiopic script inside en/om output should fail
    assert _target_script_valid("ሰላም water", "en") is False
    assert _target_script_valid("ሰላም", "om") is False


def test_partial_dictionary_confidence_cap():
    from backend.translate import _partial_dict_translate

    fake_dict = {
        "en|om|hello": "akkam",
        "en|om|world": "addunyaa",
    }
    # Both content words hit -> coverage 1.0 -> capped at 65.0%
    result, conf = _partial_dict_translate("hello world", "en", "om", fake_dict)
    assert result is not None
    assert conf <= 65.0
    assert conf >= 50.0


def test_partial_dictionary_ignores_function_words():
    from backend.translate import _partial_dict_translate

    fake_dict = {
        "en|om|this": "kana",
        "en|om|is": "jira",
    }
    # Only function words in input/dict -> should NOT produce a partial hit
    result, conf = _partial_dict_translate("this is", "en", "om", fake_dict)
    assert result is None
    assert conf == 0.0


def test_quality_agent_low_confidence():
    from agents.quality_agent import QualityAgent

    qa = QualityAgent()
    ok, reason = qa.check("source text", "translated text", confidence=30.0)
    assert ok is False
    assert "Low confidence" in reason


def test_quality_agent_empty_output():
    from agents.quality_agent import QualityAgent

    qa = QualityAgent()
    ok, reason = qa.check("source", "", confidence=90.0)
    assert ok is False
    assert "Empty" in reason


def test_quality_agent_length_ratio():
    from agents.quality_agent import QualityAgent

    qa = QualityAgent()
    # Very long output compared to short source -> suspicious ratio
    ok, reason = qa.check("a", "word " * 50, confidence=80.0)
    assert ok is False
    assert "ratio" in reason.lower()


def test_quality_agent_pass():
    from agents.quality_agent import QualityAgent

    qa = QualityAgent()
    ok, reason = qa.check("I drink water", "Ani bishaan nan dhuga", confidence=100.0)
    assert ok is True
    assert reason == "OK"


if __name__ == "__main__":
    print("Running confidence & quality tests...")
    test_target_script_validation_amharic()
    test_target_script_validation_latin()
    test_partial_dictionary_confidence_cap()
    test_partial_dictionary_ignores_function_words()
    test_quality_agent_low_confidence()
    test_quality_agent_empty_output()
    test_quality_agent_length_ratio()
    test_quality_agent_pass()
    print("✅ All confidence & quality tests passed!")
