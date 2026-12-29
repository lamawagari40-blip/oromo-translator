"""Word-level vocabulary — custom tokenizer built from scratch.

Special IDs (must match training):
    <pad>=0, <sos>=1, <eos>=2, <unk>=3,
    <2om>=4, <2am>=5, <2en>=6

The training pipeline saves `vocab_trilingual.pkl` which contains an
instance of this class. The live backend uses the *same* class (defined in
backend/model.py) and a custom unpickler to map __main__.Vocab → that class.
"""

from .special_tokens import (
    PAD_TOKEN, SOS_TOKEN, EOS_TOKEN, UNK_TOKEN,
    TAG_OM, TAG_AM, TAG_EN,
    PAD_ID, SOS_ID, EOS_ID, UNK_ID,
    TAG_OM_ID, TAG_AM_ID, TAG_EN_ID,
)


class Vocab:
    def __init__(self, sentences=None, min_freq=10):
        self.word2id = {}
        self.id2word = {}

        # pre-register the special tokens in exact order
        specials = [
            PAD_TOKEN, SOS_TOKEN, EOS_TOKEN, UNK_TOKEN,
            TAG_OM, TAG_AM, TAG_EN,
        ]
        for tok in specials:
            self.add_token(tok)

        # optional: build from sentences
        if sentences:
            self.build_from_sentences(sentences, min_freq=min_freq)

    # ------------------------------------------------------------
    def add_token(self, token):
        if token not in self.word2id:
            idx = len(self.word2id)
            self.word2id[token] = idx
            self.id2word[idx] = token
        return self.word2id[token]

    # ------------------------------------------------------------
    def build_from_sentences(self, sentences, min_freq=10):
        counts = {}
        for sentence in sentences:
            for w in str(sentence).strip().split():
                counts[w] = counts.get(w, 0) + 1
        for w, c in sorted(counts.items(), key=lambda x: -x[1]):
            if c >= min_freq and w not in self.word2id:
                self.add_token(w)

    # ------------------------------------------------------------
    def encode(self, text):
        """Convert text → list of token IDs wrapped in <sos> / <eos>."""
        tokens = [
            self.word2id.get(w, UNK_ID)
            for w in str(text).strip().split()
        ]
        return [SOS_ID] + tokens + [EOS_ID]

    def decode(self, ids):
        """Convert a list of token IDs back to a list of token strings."""
        return [self.id2word.get(int(i), UNK_TOKEN) for i in ids]

    # ------------------------------------------------------------
    def __len__(self):
        return len(self.word2id)

    def __contains__(self, token):
        return token in self.word2id

    # ------------------------------------------------------------
    def save_pickle(self, path):
        import pickle
        with open(path, "wb") as f:
            pickle.dump(self, f)

    @staticmethod
    def load_pickle(path):
        import pickle
        with open(path, "rb") as f:
            return pickle.load(f)


if __name__ == "__main__":
    v = Vocab()
    print("len :", len(v))
    print("ids :", {t: v.word2id[t] for t in v.word2id})
    print("enc :", v.encode("<2en> ani mana nan deema"))
    print("dec :", v.decode(v.encode("<2en> ani mana nan deema")))
