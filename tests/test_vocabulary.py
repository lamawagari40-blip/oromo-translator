"""Tests for the custom Vocab class."""

import sys
from pathlib import Path

# Make 2_preprocess/tokenization importable
sys.path.insert(0, str(Path("2_preprocess/tokenization").resolve()))

from vocabulary import Vocab


def test_vocab_specials():
    v = Vocab()
    assert v.word2id["<pad>"] == 0
    assert v.word2id["<sos>"] == 1
    assert v.word2id["<eos>"] == 2
    assert v.word2id["<unk>"] == 3
    assert v.word2id["<2om>"] == 4
    assert v.word2id["<2am>"] == 5
    assert v.word2id["<2en>"] == 6


def test_vocab_encode_decode():
    v = Vocab()
    ids = v.encode("<2en> akkam nagumaa")
    assert ids[0] == 1          # <sos>
    assert ids[-1] == 2         # <eos>
    tokens = v.decode(ids)
    assert tokens[0] == "<sos>"
    assert tokens[-1] == "<eos>"
