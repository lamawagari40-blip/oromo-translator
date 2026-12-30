"""Dictionary tool — wrapper around the DictionaryAgent."""

from agents.specialized.dictionary_agent import DictionaryAgent


class DictionaryTool:
    def __init__(self):
        self.agent = DictionaryAgent()

    def run(self, text, src, tgt):
        return self.agent.translate(text, src, tgt)
