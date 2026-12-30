"""Short-term memory — keeps the latest items in a bounded list."""

from collections import deque


class ShortTermMemory:
    def __init__(self, maxlen=15):
        self.items = deque(maxlen=maxlen)

    def add(self, item):
        self.items.appendleft(item)

    def get_all(self):
        return list(self.items)

    def clear(self):
        self.items.clear()
