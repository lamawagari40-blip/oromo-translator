"""Dictionary lookup agent — uses the canonical HF dictionary."""

from backend.loaders import load_hybrid_dict


class DictionaryAgent:
    def __init__(self):
        self.data = load_hybrid_dict()

    def translate(self, text, src, tgt):
        clean_input = text.lower().strip()
        lookup_key = f"{src}|{tgt}|{clean_input}"
        if lookup_key in self.data:
            return self.data[lookup_key]
        return None
