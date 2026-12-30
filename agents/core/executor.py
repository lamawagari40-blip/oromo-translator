"""Executor — runs agents in the order defined by the Planner."""

from .state import AgentState


class Executor:
    def __init__(self, orchestrator):
        self.orchestrator = orchestrator

    def execute(self, model, vocab, text, src=None, tgt="en"):
        state = AgentState(text=text, src=src, tgt=tgt)

        result = self.orchestrator.run(
            model=model,
            vocab=vocab,
            text=text,
            src=src,
            tgt=tgt,
        )

        state.result = result
        state.ok = result.get("ok", True)
        state.reason = result.get("reason", "")
        state.src = result.get("src", src)
        state.add_step("orchestrator", result)
        return state
