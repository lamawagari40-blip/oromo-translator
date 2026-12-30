"""Tests for error handling, guardrails, and failure paths."""

import sys
from pathlib import Path
from unittest.mock import MagicMock, patch
import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))


def test_empty_input_normalization():
    from backend.translate import _normalize

    assert _normalize("") == ""
    assert _normalize("   ") == ""
    assert _normalize("!!! ??? ...") == ""


def test_guardrails_permissions():
    from agents.guardrails.permissions import (
        is_allowed_lang,
        is_allowed_input,
        MAX_INPUT_LENGTH,
    )

    assert is_allowed_lang("om") is True
    assert is_allowed_lang("am") is True
    assert is_allowed_lang("en") is True
    assert is_allowed_lang("fr") is False

    assert is_allowed_input("hello") is True
    assert is_allowed_input("") is False
    assert is_allowed_input("x" * (MAX_INPUT_LENGTH + 1)) is False


def test_guardrails_validation():
    from agents.guardrails.validation import validate_result

    ok, reason = validate_result("not a dict")
    assert ok is False
    assert "dictionary" in reason.lower()

    ok, reason = validate_result({"text": "hello"})
    assert ok is False
    assert "Missing key" in reason

    ok, reason = validate_result({
        "text": "hello",
        "confidence": 90.0,
        "source": "dictionary_exact",
    })
    assert ok is True
    assert reason == "OK"


def test_failed_neural_generation_guard():
    """Neural output with empty/invalid script should return source='failed'."""
    from backend.translate import translate_with_metadata

    fake_model = MagicMock()
    fake_model.eval = MagicMock()
    # Real Encoder returns 2D hidden [batch, hid_dim]
    fake_model.encoder.return_value = (
        torch.zeros(1, 4, 512),
        torch.zeros(1, 256),
    )

    # Force decoder to immediately output <eos> -> empty translation
    def fake_decoder(inp, hidden, cell, enc_out):
        logits = torch.zeros(1, 9)
        logits[0, 2] = 10.0  # <eos>
        return logits, hidden, cell

    fake_model.decoder.side_effect = fake_decoder

    class _V:
        word2id = {
            "<pad>": 0, "<sos>": 1, "<eos>": 2, "<unk>": 3,
            "<2om>": 4, "<2am>": 5, "<2en>": 6,
        }
        id2word = {v: k for k, v in word2id.items()}

        def encode(self, text):
            return [1, 2]

    with patch("backend.translate.load_hybrid_dict", return_value={}):
        text, conf, source, meta = translate_with_metadata(
            model=fake_model,
            vocab=_V(),
            sentence="hello world",
            src_lang="en",
            tgt_lang="am",
        )

    assert source == "failed"
    assert meta["model_invoked"] is True
    assert "training" in text.lower() or "failed" in text.lower()


def test_orchestrator_marks_failed_as_not_ok():
    from agents.orchestrator import TranslationOrchestrator

    orch = TranslationOrchestrator()

    # Mock dictionary miss and failed backend response
    with patch.object(orch.dictionary, "translate", return_value=None), \
         patch.object(orch.translator, "translate", return_value=(
             "[Model is still training: Please try again later]",
             10.0,
             "failed",
             {
                 "direction": "en->om",
                 "engine": "neural_model",
                 "dictionary_match": False,
                 "model_invoked": True,
                 "inference_ms": 500.0,
             },
         )):
        result = orch.run(
            model=MagicMock(),
            vocab=MagicMock(),
            text="hello",
            src="en",
            tgt="om",
        )

    assert result["source"] == "failed"
    assert result["ok"] is False
    assert result["meta"]["model_invoked"] is True


if __name__ == "__main__":
    print("Running error handling & guardrails tests...")
    test_empty_input_normalization()
    test_guardrails_permissions()
    test_guardrails_validation()
    test_failed_neural_generation_guard()
    test_orchestrator_marks_failed_as_not_ok()
    print("✅ All error handling tests passed!")
