from .config import DICT_PATH
from backend.loaders import load_hybrid_dict


class DictionaryAgent:
    def __init__(self):
        self.data = load_hybrid_dict()

    def translate(self, text, src, tgt):
        clean_input = text.lower().strip()
        # Match the exact key format used in backend/translate.py
        lookup_key = f"{src}|{tgt}|{clean_input}"
        if lookup_key in self.data:
            return self.data[lookup_key]
        return None
