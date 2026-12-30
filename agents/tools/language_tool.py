"""Language tool — wrapper around the LanguageDetectionAgent."""

from agents.specialized.language_detection_agent import LanguageDetectionAgent


class LanguageTool:
    def __init__(self):
        self.agent = LanguageDetectionAgent()

    def run(self, text):
        return self.agent.detect(text)
