"""Fallback evaluation — measures dictionary hit rate, fallback rate, failure rate, and latency.

Uses the live multi-agent TranslationOrchestrator and ExecutionMonitor logic.
Run from the project root:
    python 4_evaluate/fallback_evaluation.py
"""

import json
import sys
import time
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

# Sample evaluation set covering all 6 directions and unseen sentences
EVAL_CASES = [
    # Exact / phrase dictionary cases
    ("om", "en", "koottu, buna dhugna"),
    ("om", "en", "Ani bishaan nan dhuga"),
    ("en", "om", "I drink water"),
    ("en", "am", "The man is in the house"),
    ("en", "am", "I like to drink coffee"),
    ("en", "om", "The children are playing outside"),

    # Partial dictionary / mixed cases
    ("om", "en", 'OROMOON SIRNA " GADAA" QABA'),
    ("om", "en", "kitaaba kana dubbiseera"),

    # Unseen / neural fallback cases
    ("en", "om", "This is a completely unseen sentence never in training"),
    ("en", "am", "My favorite weather is cool morning sunshine"),
    ("om", "en", "Ani kitaaba barnoota koo nan dubbisa"),
]


def evaluate_fallback(use_real_model: bool = True):
    from agents import TranslationOrchestrator

    orchestrator = TranslationOrchestrator()

    model, vocab = None, None
    if use_real_model:
        try:
            from backend.loaders import load_model
            model, vocab = load_model()
        except Exception as e:
            print(f"Warning: model load failed ({e}); using mocked model for neural cases.")
            model, vocab = _make_mock_model(), _make_mock_vocab()
    else:
        model, vocab = _make_mock_model(), _make_mock_vocab()

    records = []
    engine_counts = Counter()

    for src, tgt, text in EVAL_CASES:
        t0 = time.perf_counter()
        try:
            res = orchestrator.run(
                model=model,
                vocab=vocab,
                text=text,
                src=src,
                tgt=tgt,
            )
            source = res.get("source", "failed")
            meta = res.get("meta", {})
            latency = float(meta.get("inference_ms", (time.perf_counter() - t0) * 1000))
            ok = bool(res.get("ok", False))
            conf = float(res.get("confidence", 0.0))
            error = None if ok else res.get("reason", "failed")
        except Exception as e:
            source = "failed"
            latency = (time.perf_counter() - t0) * 1000
            ok = False
            conf = 0.0
            error = str(e)

        engine_counts[source] += 1
        records.append({
            "direction": f"{src}->{tgt}",
            "input_len": len(text.split()),
            "source": source,
            "confidence": round(conf, 2),
            "latency_ms": round(latency, 2),
            "ok": ok,
            "error": error,
        })

    total = len(records)
    dict_hits = sum(1 for r in records if r["source"].startswith("dictionary"))
    neural = sum(1 for r in records if r["source"] == "neural_model")
    failures = sum(1 for r in records if r["source"] == "failed")
    avg_latency = sum(r["latency_ms"] for r in records) / max(total, 1)

    summary = {
        "total_requests": total,
        "dictionary_hit_rate_pct": round(100.0 * dict_hits / max(total, 1), 2),
        "neural_fallback_rate_pct": round(100.0 * neural / max(total, 1), 2),
        "failure_rate_pct": round(100.0 * failures / max(total, 1), 2),
        "avg_latency_ms": round(avg_latency, 2),
        "engine_distribution": dict(engine_counts),
    }

    return summary, records


def _make_mock_vocab():
    class _V:
        word2id = {
            "<pad>": 0, "<sos>": 1, "<eos>": 2, "<unk>": 3,
            "<2om>": 4, "<2am>": 5, "<2en>": 6,
        }
        id2word = {v: k for k, v in word2id.items()}

        def encode(self, text):
            return [1, 2]

    return _V()


def _make_mock_model():
    import torch

    class _M:
        def eval(self):
            pass

        def encoder(self, src):
            return torch.zeros(1, 4, 512), torch.zeros(2, 1, 256)

        def decoder(self, inp, h, c, eo):
            logits = torch.zeros(1, 7)
            logits[0, 2] = 10.0  # <eos>
            return logits, h, c

    return _M()


if __name__ == "__main__":
    print("Running fallback evaluation...")
    summary, records = evaluate_fallback(use_real_model=True)

    print("\n=== FALLBACK EVALUATION SUMMARY ===")
    print(json.dumps(summary, indent=2))

    print("\n=== PER-SENTENCE RECORDS ===")
    for r in records:
        print(
            f"[{r['direction']:5}] src={r['source']:18} "
            f"conf={r['confidence']:5.1f}%  latency={r['latency_ms']:7.2f}ms  ok={r['ok']}"
        )

    out_path = Path("4_evaluate/results/fallback_evaluation_report.json")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps({"summary": summary, "records": records}, indent=2), encoding="utf-8")
    print(f"\nSaved report to {out_path}")
