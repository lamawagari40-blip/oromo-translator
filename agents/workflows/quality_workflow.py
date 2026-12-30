"""Quality workflow — runs quality checks on a translation result."""

from agents.specialized.quality_agent import QualityAgent


class QualityWorkflow:
    def __init__(self):
        self.quality = QualityAgent()

    def run(self, source, translation, confidence=1.0):
        return self.quality.check(source, translation, confidence)
