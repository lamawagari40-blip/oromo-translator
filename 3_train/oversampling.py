"""Oversampling utilities — rebalance target-language distribution.

Cleaned dataset target-tag skew (approximate):
    <2en>: ~752k
    <2am>: ~607k
    <2om>: ~144k  (~9.6%)

Oversampling <2om>-target pairs by factor=3 brings the training distribution
closer to balanced so en->om and am->om directions are learned better.
"""

import random


def detect_target_tag(src_ids, id2word):
    """Return routing tag (<2om>|<2am>|<2en>) found in source tokens, else None."""
    for i in src_ids[:4]:
        w = id2word.get(int(i), "")
        if w in ("<2om>", "<2am>", "<2en>"):
            return w
    return None


def oversample_om_target(src, tgt, id2word, factor=3, seed=42):
    """Duplicate pairs whose source routing tag is <2om> so target-om is balanced.

    Args:
        src, tgt: lists of token-ID lists (parallel)
        id2word : dict {int: str}
        factor  : total multiplicity for <2om>-target pairs (e.g., 3 -> 3x)
        seed    : RNG seed

    Returns:
        new_src, new_tgt, stats_dict
    """
    random.seed(seed)
    new_src, new_tgt = [], []
    added_om = 0
    counts = {"<2om>": 0, "<2am>": 0, "<2en>": 0, "other": 0}

    for s, t in zip(src, tgt):
        tag = detect_target_tag(s, id2word)
        new_src.append(s)
        new_tgt.append(t)
        if tag in counts:
            counts[tag] += 1
        else:
            counts["other"] += 1

        if tag == "<2om>":
            for _ in range(factor - 1):
                new_src.append(s)
                new_tgt.append(t)
                added_om += 1

    stats = {
        "original": len(src),
        "after_oversample": len(new_src),
        "added_om_pairs": added_om,
        "factor": factor,
        "tag_counts_before": counts,
    }
    return new_src, new_tgt, stats


if __name__ == "__main__":
    id2word = {1: "<sos>", 2: "<eos>", 4: "<2om>", 5: "<2am>", 6: "<2en>", 7: "hello"}
    src = [[1, 6, 7, 2], [1, 4, 7, 2], [1, 5, 7, 2], [1, 4, 7, 2]]
    tgt = [[1, 7, 2]] * 4
    ns, nt, st = oversample_om_target(src, tgt, id2word, factor=3)
    print("stats:", st)
    assert len(ns) == 4 + 2 * (3 - 1)
    print("✅ oversample_om_target works")
