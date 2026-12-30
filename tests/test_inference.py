"""Tests for the inference/serving helper functions."""

from pathlib import Path


def test_response_dataclass_importable():
    # Verify that 5_serve/response.py exists and defines TranslationResponse
    path = Path("5_serve/response.py")
    assert path.exists()
    text = path.read_text(encoding="utf-8")
    assert "class TranslationResponse" in text


def test_postprocess_exists():
    path = Path("5_serve/postprocess.py")
    assert path.exists()
    text = path.read_text(encoding="utf-8")
    assert "def fix_spacing" in text
