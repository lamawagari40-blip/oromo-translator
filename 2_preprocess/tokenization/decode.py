"""Decode token-ID arrays back to text."""

from .special_tokens import PAD_ID, SOS_ID, EOS_ID


def decode_ids(ids, vocab):
    """IDs → space-joined string (skips pad/sos/eos, skips <unk> tags)."""
    words = []
    for i in ids:
        i = int(i)
        if i in (PAD_ID, SOS_ID, EOS_ID):
            continue
        w = vocab.id2word.get(i, "")
        if w and not w.startswith("<"):
            words.append(w)
    return " ".join(words)


def decode_batch(batch_ids, vocab):
    """Decode a list of ID lists."""
    return [decode_ids(seq, vocab) for seq in batch_ids]
