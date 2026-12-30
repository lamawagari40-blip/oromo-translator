"""Translation tool — wrapper around the neural translation agent."""

from agents.specialized.translation_agent import TranslationAgent


class TranslationTool:
    def __init__(self):
        self.agent = TranslationAgent()

    def run(self, model, vocab, text, src, tgt):
        return self.agent.translate(
            model=model,
            vocab=vocab,
            text=text,
            src=src,
            tgt=tgt,
        )
