class LanguageDetectionAgent:
    def detect(self, text):
        text = text.strip()

        # Amharic uses Ethiopic script
        if any("\u1200" <= ch <= "\u137F" for ch in text):
            return "am"

        # Simple Oromoo hints (Latin script)
        oromo_hints = (
            "akkam", "nagaan", "dhuftan", "barnoota",
            "galatoomi", "keessa", "irraa", "mana"
        )
        lower = text.lower()
        if any(word in lower for word in oromo_hints):
            return "om"

        return "en"
