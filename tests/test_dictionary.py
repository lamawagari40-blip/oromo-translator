"""Tests for the DictionaryAgent and dictionary lookup behavior.

Mocks the Hugging Face loader so tests run fast without downloading the DB.
"""

import sys
from pathlib import Path
from unittest.mock import patch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))


FAKE_DICT = {
    "en|om|hello": "akkam",
    "en|om|water": "bishaan",
    "om|en|buna": "coffee",
    "en|am|book": "መጽሐፍ",
    "om|am|buna": "ቡና",
    "en|om|how are you": "akkam jirta",
}


def _make_agent():
    with patch("agents.dictionary_agent.load_hybrid_dict", return_value=FAKE_DICT):
        from agents.dictionary_agent import DictionaryAgent
        return DictionaryAgent()


def test_exact_match():
    agent = _make_agent()
    assert agent.translate("hello", "en", "om") == "akkam"
    assert agent.translate("buna", "om", "en") == "coffee"


def test_case_and_punctuation_normalization():
    agent = _make_agent()
    assert agent.translate("Hello!", "en", "om") == "akkam"
    assert agent.translate("WATER??", "en", "om") == "bishaan"
    assert agent.translate("  book  ", "en", "am") == "መጽሐፍ"


def test_multiword_phrase():
    agent = _make_agent()
    assert agent.translate("How are you?", "en", "om") == "akkam jirta"


def test_article_stripped_fallback():
    agent = _make_agent()
    # "the water" should strip "the" and match "water"
    assert agent.translate("the water", "en", "om") == "bishaan"


def test_dictionary_miss_returns_none():
    agent = _make_agent()
    assert agent.translate("unseen phrase xyz", "en", "om") is None
    assert agent.translate("hello", "am", "om") is None


if __name__ == "__main__":
    print("Running dictionary tests...")
    test_exact_match()
    test_case_and_punctuation_normalization()
    test_multiword_phrase()
    test_article_stripped_fallback()
    test_dictionary_miss_returns_none()
    print("✅ All dictionary tests passed!")
