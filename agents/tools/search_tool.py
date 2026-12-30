"""Search tool — simple in-memory search over recent translations."""


class SearchTool:
    def __init__(self, history=None):
        self.history = history or []

    def search(self, query):
        q = (query or "").strip().lower()
        if not q:
            return []
        return [
            item for item in self.history
            if q in str(item).lower()
        ]
