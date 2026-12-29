"""Encode text lines into token-ID arrays using Vocab.

Usage:
    from .vocabulary import Vocab
    from .encode import encode_line, encode_lines
"""

from .special_tokens import SOS_ID, EOS_ID, UNK_ID


def encode_line(text, vocab):
    """Encode one line → [SOS_ID, ...ids..., EOS_ID]."""
    tokens = str(text).strip().split()
    ids = [vocab.word2id.get(w, UNK_ID) for w in tokens]
    return [SOS_ID] + ids + [EOS_ID]


def encode_lines(lines, vocab):
    """Encode a list of lines (batch)."""
    return [encode_line(t, vocab) for t in lines]
