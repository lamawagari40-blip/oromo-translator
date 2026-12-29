"""Automatic error analysis — categorize outputs from a held-out run.

Categories:
    empty_output         — empty string
    punctuation_only     — no letter/digit/Ethiopic content
    repeated_glyph       — e.g. 'ዐዐዐ' or '...'
    too_long             — > 2× reference length
    latin_in_amharic     — Latin chars in an Amharic target
    ethiopic_in_latin    — Ethiopic chars in a non-Amharic target
"""

import re
from collections import Counter, defaultdict


def is_ethiopic(s):
    return bool(re.search(r"[\u1200-\u137F]", s))


def is_latin(s):
    return bool(re.search(r"[A-Za-z]", s))


def categorize(src, ref, hyp, tgt_lang):
    """Return an error category string, or None if the output looks fine."""
    hyp = (hyp or "").strip()

    if not hyp:
        return "empty_output"

    if not re.search(r"[A-Za-z0-9\u1200-\u137F]", hyp):
        return "punctuation_only"

    if re.search(r"([^a-zA-Z0-9\s])\1{2,}", hyp):
        return "repeated_glyph"

    if len(hyp.split()) > 2 * max(len(ref.split()), 1):
        return "too_long"

    if tgt_lang == "am" and is_latin(hyp) and not is_ethiopic(hyp):
        return "latin_in_amharic"

    if tgt_lang in ("en", "om") and is_ethiopic(hyp):
        return "ethiopic_in_latin"

    return None


def analyze(examples):
    """examples: list of dicts {src, ref, hyp, tgt_lang}.

    Returns:
        counter  : Counter of category → count
        samples  : dict category → first 3 example dicts
    """
    counter = Counter()
    samples = defaultdict(list)

    for ex in examples:
        cat = categorize(ex["src"], ex["ref"], ex["hyp"], ex.get("tgt_lang", "en"))
        if cat:
            counter[cat] += 1
            if len(samples[cat]) < 3:
                samples[cat].append(ex)

    return counter, dict(samples)


if __name__ == "__main__":
    exs = [
        {"src": "Boru", "ref": "Tomorrow", "hyp": "", "tgt_lang": "en"},
        {"src": "Akkam", "ref": "How are you?", "hyp": ":", "tgt_lang": "en"},
        {"src": "Ani", "ref": "I", "hyp": "I", "tgt_lang": "en"},
    ]
    c, s = analyze(exs)
    print(dict(c))
    print(s)
