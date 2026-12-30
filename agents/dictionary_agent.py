"""Dictionary agent — normalizes input and queries the SQLite dictionary."""

import re
from backend.loaders import load_hybrid_dict


class DictionaryAgent:
    def __init__(self):
        self.data = load_hybrid_dict()

    def _normalize(self, text):
        t = str(text).lower().strip()
        t = re.sub(r"[^\w\s]", " ", t)
        return re.sub(r"\s+", " ", t).strip()

    def translate(self, text, src, tgt):
        clean_input = self._normalize(text)
        lookup_key = f"{src}|{tgt}|{clean_input}"
        if lookup_key in self.data:
            return str(self.data[lookup_key])

        # Article-stripped fallback (a/an/the)
        no_art = re.sub(r"\b(a|an|the)\b ", "", clean_input).strip()
        lookup_key_no_art = f"{src}|{tgt}|{no_art}"
        if lookup_key_no_art in self.data:
            return str(self.data[lookup_key_no_art])

        return None
