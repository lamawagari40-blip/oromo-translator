"""Post-processing — detokenize, spacing fix, garbage guards, confidence."""

import re

SPECIAL = {"<2am>", "<2om>", "<2en>", "<unk>", "<pad>", "<sos>", "<eos>"}
STOP = ["and", "the", "a", "of", "to", "in", "is", "that"]


def detokenize(ids, id2word):
    """Drop special IDs and join words."""
    words = []
    for i in ids:
        w = id2word.get(int(i), "")
        if not w or w in SPECIAL:
            continue
        words.append(w)
    return words


def fix_spacing(text):
    return re.sub(r"\s+([,.!?])", r"\1", text)


def is_garbage(words):
    """True if the output should be replaced by the training notice."""
    joined = " ".join(words)
    if re.search(r"([^a-zA-Z0-9\s])\1{2,}", joined):
        return True
    if len(words) < 5 and all(w.lower() in STOP or w in [",", "."] for w in words):
        return True
    return False


def mean_confidence(probs):
    return (sum(probs) / len(probs) * 100) if probs else 0.0
