"""Evaluation metrics — BLEU, chrF++, TER, exact match, bootstrap CI."""

import random
import re
import statistics
import sacrebleu


def normalize_text(text):
    """Lowercase, strip punctuation, collapse spaces — for exact-match scoring."""
    t = str(text).lower().strip()
    t = re.sub(r"[^\w\s]", "", t)
    return re.sub(r"\s+", " ", t).strip()


def bleu(hyps, refs):
    """Corpus BLEU."""
    return sacrebleu.corpus_bleu(hyps, [refs]).score


def chrf(hyps, refs):
    """chrF++ (character n-gram F-score, word_order=2)."""
    return sacrebleu.corpus_chrf(hyps, [refs], word_order=2).score


def ter(hyps, refs):
    """Translation Edit Rate (lower is better)."""
    return sacrebleu.corpus_ter(hyps, [refs]).score


def exact_match(hyps, refs):
    """% of outputs equal to references (after normalization)."""
    if not hyps:
        return 0.0
    n = sum(1 for h, r in zip(hyps, refs) if normalize_text(h) == normalize_text(r))
    return 100.0 * n / len(hyps)


def bootstrap_ci(hyps, refs, n=500, seed=42):
    """95% bootstrap confidence interval for BLEU."""
    if len(hyps) < 2:
        return (None, None)
    rng = random.Random(seed)
    scores = []
    for _ in range(n):
        idx = [rng.randrange(len(hyps)) for _ in hyps]
        scores.append(bleu([hyps[i] for i in idx], [refs[i] for i in idx]))
    scores.sort()
    return round(scores[int(0.025 * n)], 2), round(scores[int(0.975 * n)], 2)


def summarize(hyps, refs):
    """Return a dict of all metrics for one direction."""
    return {
        "n": len(hyps),
        "bleu": round(bleu(hyps, refs), 2),
        "bleu_ci": bootstrap_ci(hyps, refs),
        "chrfpp": round(chrf(hyps, refs), 2),
        "ter": round(ter(hyps, refs), 2),
        "exact_pct": round(exact_match(hyps, refs), 1),
    }
