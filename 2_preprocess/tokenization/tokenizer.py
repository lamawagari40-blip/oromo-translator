"""Word-level tokenizer — thin wrapper around Vocab for text <-> IDs.

Provides:
    tokenize(text)       : split into words
    encode(text, vocab)  : text -> token IDs ([<sos>, ... , <eos>])
    decode(ids, vocab)   : IDs -> text
    pad_sequences(seqs)  : pad a batch of ID lists to equal length
"""

from .vocabulary import Vocab
from .special_tokens import PAD_ID, SOS_ID, EOS_ID, UNK_ID


def tokenize(text):
    """Simple whitespace tokenizer (word-level, no BPE/subword)."""
    return str(text).strip().split()


def encode(text, vocab):
    """Tokenize then map to IDs with <sos>/<eos> wrappers."""
    tokens = tokenize(text)
    ids = [vocab.word2id.get(w, UNK_ID) for w in tokens]
    return [SOS_ID] + ids + [EOS_ID]


def decode(ids, vocab):
    """Map token IDs back to words (drops pad / sos / eos)."""
    out = []
    for i in ids:
        i = int(i)
        if i in (PAD_ID, SOS_ID, EOS_ID):
            continue
        w = vocab.id2word.get(i, "")
        if w:
            out.append(w)
    return " ".join(out)


def pad_sequences(seqs, pad_value=PAD_ID):
    """Pad a list of ID lists to the max length in the batch."""
    if not seqs:
        return []
    max_len = max(len(s) for s in seqs)
    return [list(s) + [pad_value] * (max_len - len(s)) for s in seqs]


if __name__ == "__main__":
    v = Vocab()
    v.add_token("ani")
    v.add_token("mana")
    v.add_token("nan")
    v.add_token("deema")

    text = "ani mana nan deema"
    ids = encode(text, v)
    print("ids   :", ids)
    print("decode:", decode(ids, v))

    padded = pad_sequences([[1, 2, 3], [1, 2], [1, 2, 3, 4]], pad_value=0)
    print("pad   :", padded)
