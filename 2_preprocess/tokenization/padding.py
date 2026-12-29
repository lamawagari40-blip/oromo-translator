"""Padding utilities for variable-length ID sequences."""

from .special_tokens import PAD_ID


def pad_1d(seq, max_len, pad_value=PAD_ID):
    return list(seq) + [pad_value] * (max_len - len(seq))


def pad_batch(seqs, pad_value=PAD_ID):
    """Pad list of ID lists to the max length in the batch."""
    if not seqs:
        return []
    max_len = max(len(s) for s in seqs)
    return [pad_1d(s, max_len, pad_value) for s in seqs]


def unpad(seq, pad_value=PAD_ID):
    """Remove trailing pad IDs."""
    out = list(seq)
    while out and out[-1] == pad_value:
        out.pop()
    return out
