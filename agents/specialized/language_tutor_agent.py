"""Language tutor agent — provides simple vocabulary and phrase help."""


class LanguageTutorAgent:
    def __init__(self):
        self.tips = {
            "om": "Afaan Oromoo uses Latin script. Common greeting: Akkam?",
            "am": "አማርኛ uses Ethiopic script. Common greeting: ሰላም!",
            "en": "English uses Latin script. Common greeting: Hello!",
        }

    def tip(self, lang):
        return self.tips.get(lang, "No tip available for this language.")

    def explain(self, text, lang="en"):
        return {
            "text": text,
            "language": lang,
            "tip": self.tip(lang),
        }
