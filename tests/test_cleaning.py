"""Tests for text cleaning functions."""

import importlib.util
from pathlib import Path


def _load_module(rel_path):
    path = Path(rel_path)
    spec = importlib.util.spec_from_file_location("mod", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_normalize_basic():
    normalize = _load_module("2_preprocess/cleaning/normalize.py").normalize
    text = "Baga  nagaan\u00a0dhuftan “friend” …"
    result = normalize(text)
    assert "Baga nagaan" in result
    assert '"friend"' in result
    assert "..." in result


def test_normalize_empty():
    normalize = _load_module("2_preprocess/cleaning/normalize.py").normalize
    assert normalize("") == ""
    assert normalize(None) == ""
