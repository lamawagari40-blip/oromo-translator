"""Planner — decides which agents to run and in what order."""


class Planner:
    def plan(self, text, src=None, tgt="en"):
        """Return a simple execution plan (list of agent names)."""
        plan = []

        if src is None or src == "auto":
            plan.append("language_detection")

        plan.append("dictionary")
        plan.append("translation")
        plan.append("quality")

        return plan
