"""Execution state — tracks input, intermediate steps, and final result."""


class AgentState:
    def __init__(self, text="", src=None, tgt="en"):
        self.text = text
        self.src = src
        self.tgt = tgt
        self.history = []
        self.result = None
        self.ok = False
        self.reason = ""

    def add_step(self, agent_name, output):
        self.history.append({
            "agent": agent_name,
            "output": output,
        })

    def to_dict(self):
        return {
            "text": self.text,
            "src": self.src,
            "tgt": self.tgt,
            "history": self.history,
            "result": self.result,
            "ok": self.ok,
            "reason": self.reason,
        }
