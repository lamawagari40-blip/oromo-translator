"""Translation workflow — coordinates detection → dictionary → neural."""


class TranslationWorkflow:
    def __init__(self, orchestrator):
        self.orchestrator = orchestrator

    def run(self, model, vocab, text, src=None, tgt="en"):
        return self.orchestrator.run(
            model=model,
            vocab=vocab,
            text=text,
            src=src,
            tgt=tgt,
        )
