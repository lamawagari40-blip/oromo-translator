"""Tests proving dictionary misses invoke the neural fallback model.

Uses mocks so tests run fast without loading the 326 MB checkpoint.
"""

import sys
from pathlib import Path
from unittest.mock import MagicMock, patch

# Ensure project root is importable
ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))


class _FakeVocab:
    """Minimal vocab stub for neural fallback tests."""
    def __init__(self):
        self.word2id = {
            "<pad>": 0, "<sos>": 1, "<eos>": 2, "<unk>": 3,
            "<2om>": 4, "<2am>": 5, "<2en>": 6,
            "hello": 7, "world": 8,
        }
        self.id2word = {v: k for k, v in self.word2id.items()}

    def encode(self, text):
        return [1] + [self.word2id.get(w, 3) for w in text.split()] + [2]


def test_dictionary_hit_does_not_call_model():
    """Exact dictionary match must NOT invoke the neural model."""
    from backend.translate import translate_with_metadata

    fake_dict = {"en|om|hello": "akkam"}

    with patch("backend.translate.load_hybrid_dict", return_value=fake_dict):
        model = MagicMock()
        vocab = _FakeVocab()
        text, conf, source, meta = translate_with_metadata(
            model=model, vocab=vocab,
            sentence="hello", src_lang="en", tgt_lang="om",
        )

    assert source == "dictionary_exact"
    assert conf == 100.0
    assert meta["dictionary_match"] is True
    assert meta["model_invoked"] is False
    assert not model.encoder.called


def test_dictionary_miss_calls_neural_model():
    """Dictionary miss with no partial coverage must invoke neural model."""
    from backend.translate import translate_with_metadata
    import torch

    fake_dict = {}  # empty dictionary -> guaranteed miss

    # Mock a minimal model that returns deterministic logits
    fake_model = MagicMock()
    fake_model.eval = MagicMock()
    # Real Encoder returns 2D hidden [batch, hid_dim]
    fake_model.encoder.return_value = (
        torch.zeros(1, 5, 512),
        torch.zeros(1, 256),
    )

    def fake_decoder(inp, hidden, cell, enc_out):
        logits = torch.zeros(1, 9)
        logits[0, 2] = 10.0  # force <eos>
        logits[0, 7] = 5.0   # "hello"
        return logits, hidden, cell

    fake_model.decoder.side_effect = fake_decoder

    vocab = _FakeVocab()

    with patch("backend.translate.load_hybrid_dict", return_value=fake_dict):
        text, conf, source, meta = translate_with_metadata(
            model=fake_model, vocab=vocab,
            sentence="hello", src_lang="en", tgt_lang="om",
        )

    assert meta["dictionary_match"] is False
    assert meta["model_invoked"] is True
    assert source in ("neural_model", "failed")
    assert fake_model.encoder.called


def test_partial_dictionary_blocks_neural():
    """Valid partial dictionary hit must NOT invoke neural model."""
    from backend.translate import translate_with_metadata

    fake_dict = {
        "en|om|hello": "akkam",
        "en|om|world": "addunyaa",
    }

    with patch("backend.translate.load_hybrid_dict", return_value=fake_dict):
        model = MagicMock()
        vocab = _FakeVocab()
        text, conf, source, meta = translate_with_metadata(
            model=model, vocab=vocab,
            sentence="hello world", src_lang="en", tgt_lang="om",
        )

    # Either exact full match or partial match, but never neural
    assert meta["model_invoked"] is False
    assert source in ("dictionary_exact", "dictionary_phrase", "dictionary_partial")
    assert not model.encoder.called


if __name__ == "__main__":
    print("Running neural fallback tests...")
    test_dictionary_hit_does_not_call_model()
    test_dictionary_miss_calls_neural_model()
    test_partial_dictionary_blocks_neural()
    print("✅ All neural fallback tests passed!")
