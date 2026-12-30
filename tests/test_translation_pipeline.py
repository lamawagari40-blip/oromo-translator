"""End-to-end tests for the multi-agent translation pipeline and metadata."""

import sys
from pathlib import Path
from unittest.mock import MagicMock, patch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))


def _make_orchestrator_with_dict(fake_dict):
    with patch("agents.dictionary_agent.load_hybrid_dict", return_value=fake_dict):
        from agents.orchestrator import TranslationOrchestrator
        return TranslationOrchestrator()


def test_exact_dictionary_routing_and_metadata():
    fake_dict = {"en|om|hello": "akkam"}
    orch = _make_orchestrator_with_dict(fake_dict)

    res = orch.run(
        model=MagicMock(),
        vocab=MagicMock(),
        text="Hello!",
        src="en",
        tgt="om",
    )

    assert res["text"] == "akkam"
    assert res["confidence"] == 100.0
    assert res["source"] == "dictionary_exact"
    assert res["ok"] is True
    assert res["src"] == "en"
    assert res["tgt"] == "om"

    meta = res["meta"]
    assert meta["direction"] == "en->om"
    assert meta["engine"] == "dictionary"
    assert meta["dictionary_match"] is True
    assert meta["model_invoked"] is False
    assert meta["inference_ms"] >= 0.0


def test_neural_routing_and_metadata():
    orch = _make_orchestrator_with_dict({})

    # Mock translator to return neural_model
    fake_meta = {
        "direction": "en->om",
        "engine": "neural_model",
        "dictionary_match": False,
        "model_invoked": True,
        "inference_ms": 850.0,
    }
    with patch.object(
        orch.translator,
        "translate",
        return_value=("Ani bishaan nan dhuga", 40.0, "neural_model", fake_meta),
    ):
        res = orch.run(
            model=MagicMock(),
            vocab=MagicMock(),
            text="I drink water",
            src="en",
            tgt="om",
        )

    assert res["source"] == "neural_model"
    assert res["confidence"] == 40.0
    assert res["ok"] is False  # < 50% confidence threshold
    assert "Low confidence" in res["reason"]
    assert res["meta"]["model_invoked"] is True
    assert res["meta"]["dictionary_match"] is False


def test_partial_dictionary_routing():
    orch = _make_orchestrator_with_dict({})
    fake_meta = {
        "direction": "om->en",
        "engine": "dictionary_partial",
        "dictionary_match": True,
        "model_invoked": False,
        "inference_ms": 1.2,
    }
    with patch.object(
        orch.translator,
        "translate",
        return_value=("oromoon sirna Gadaa system have", 50.0, "dictionary_partial", fake_meta),
    ):
        res = orch.run(
            model=MagicMock(),
            vocab=MagicMock(),
            text='OROMOON SIRNA " GADAA" QABA',
            src="om",
            tgt="en",
        )

    assert res["source"] == "dictionary_partial"
    assert res["confidence"] == 50.0
    assert res["meta"]["dictionary_match"] is True
    assert res["meta"]["model_invoked"] is False


def test_auto_language_detection_routing():
    fake_dict = {"om|en|akkam": "How are you?"}
    orch = _make_orchestrator_with_dict(fake_dict)

    res = orch.run(
        model=MagicMock(),
        vocab=MagicMock(),
        text="akkam",
        src="auto",
        tgt="en",
    )

    assert res["src"] == "om"
    assert res["tgt"] == "en"
    assert res["source"] == "dictionary_exact"
    assert res["text"] == "How are you?"
    assert res["meta"]["direction"] == "om->en"


def test_failed_source_sets_ok_false():
    orch = _make_orchestrator_with_dict({})
    fake_meta = {
        "direction": "en->am",
        "engine": "neural_model",
        "dictionary_match": False,
        "model_invoked": True,
        "inference_ms": 900.0,
    }
    with patch.object(
        orch.translator,
        "translate",
        return_value=(
            "[Model is still training: Please try again later]",
            20.0,
            "failed",
            fake_meta,
        ),
    ):
        res = orch.run(
            model=MagicMock(),
            vocab=MagicMock(),
            text="unseen sentence",
            src="en",
            tgt="am",
        )

    assert res["source"] == "failed"
    assert res["ok"] is False
    assert res["meta"]["model_invoked"] is True


if __name__ == "__main__":
    print("Running translation pipeline integration tests...")
    test_exact_dictionary_routing_and_metadata()
    test_neural_routing_and_metadata()
    test_partial_dictionary_routing()
    test_auto_language_detection_routing()
    test_failed_source_sets_ok_false()
    print("✅ All translation pipeline tests passed!")
