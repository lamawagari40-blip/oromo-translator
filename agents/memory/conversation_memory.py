"""Conversation memory — tracks turn-by-turn messages."""


class ConversationMemory:
    def __init__(self, max_turns=50):
        self.max_turns = max_turns
        self.turns = []

    def add_turn(self, role, content):
        self.turns.append({
            "role": role,
            "content": content,
        })
        if len(self.turns) > self.max_turns:
            self.turns = self.turns[-self.max_turns:]

    def get_history(self):
        return list(self.turns)

    def clear(self):
        self.turns.clear()
