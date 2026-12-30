"""Tutor workflow — runs the language tutor agent."""

from agents.specialized.language_tutor_agent import LanguageTutorAgent


class TutorWorkflow:
    def __init__(self):
        self.tutor = LanguageTutorAgent()

    def run(self, text, lang="en"):
        return self.tutor.explain(text, lang)
