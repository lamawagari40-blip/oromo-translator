"""Tests for tokenization functions."""

import importlib.util
from pathlib import Path


def _load_module(rel_path):
    path = Path(rel_path)
    spec = importlib.util.spec_from_file_location("mod", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_special_tokens_exist():
    mod = _load_module("2_preprocess/tokenization/special_tokens.py")
    assert mod.PAD_ID == 0
    assert mod.SOS_ID == 1
    assert mod.EOS_ID == 2
    assert mod.UNK_ID == 3


def test_language_tags():
    mod = _load_module("2_preprocess/tokenization/special_tokens.py")
    assert mod.LANG_TO_TAG["om"] == "<2om>"
    assert mod.LANG_TO_TAG["am"] == "<2am>"
    assert mod.LANG_TO_TAG["en"] == "<2en>"
