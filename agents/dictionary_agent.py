import json
from pathlib import Path
from .config import DICT_PATH


class DictionaryAgent:
    def __init__(self, path=DICT_PATH):
        self.path = Path(path)
        self.data = {}
        self._load()

    def _load(self):
        if self.path.exists():
            with open(self.path, "r", encoding="utf-8") as f:
                self.data = json.load(f)

    def translate(self, text, src, tgt):
        clean_text = text.strip()
        if not clean_text:
            return None

        # Check trilingual key formats such as "om-en", "en-am", etc.
        key = f"{src}-{tgt}"
        if isinstance(self.data, dict):
            table = self.data.get(key, None)
            if isinstance(table, dict):
                return table.get(clean_text) or table.get(clean_text.lower())

            # Check direct top-level lookup if dictionary is flat
            val = self.data.get(clean_text) or self.data.get(clean_text.lower())
            if isinstance(val, dict):
                return val.get(tgt)

        return None
