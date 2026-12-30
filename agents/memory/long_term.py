"""Long-term memory — simple persistent dictionary store (JSON file)."""

import json
from pathlib import Path


class LongTermMemory:
    def __init__(self, path="agents/memory/long_term_store.json"):
        self.path = Path(path)
        self.data = {}
        self._load()

    def _load(self):
        if self.path.exists():
            with open(self.path, "r", encoding="utf-8") as f:
                self.data = json.load(f)

    def save(self):
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with open(self.path, "w", encoding="utf-8") as f:
            json.dump(self.data, f, ensure_ascii=False, indent=2)

    def set(self, key, value):
        self.data[key] = value
        self.save()

    def get(self, key, default=None):
        return self.data.get(key, default)
