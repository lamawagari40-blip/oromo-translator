class LanguageDetectionAgent:
    def detect(self, text):
        text = text.strip()
        if not text:
            return "en"

        # 1. Amharic uses Ethiopic script
        if any("\u1200" <= ch <= "\u137F" for ch in text):
            return "am"

        lower = text.lower()

        # 2. Common Afaan Oromoo hints
        oromo_hints = (
            "akkam", "nagaan", "dhuftan", "barnoota", "galatoomi",
            "keessa", "irraa", "mana", "nama", "waan", "kana",
            "sana", "jira", "jirtu", "tokko", "lama", "sadii",
            "booda", "dura", "gara", "irra", "waliin", "hin"
        )

        # 3. Common English hints
        english_hints = (
            "the", "is", "are", "am", "how", "what", "where", "when",
            "why", "who", "hello", "hi", "good", "morning", "please",
            "thank", "you", "yes", "no", "and", "for", "with", "from"
        )

        words = lower.split()

        oromo_score = sum(1 for w in words if w in oromo_hints)
        english_score = sum(1 for w in words if w in english_hints)

        if oromo_score > english_score:
            return "om"
        if english_score > oromo_score:
            return "en"

        # Fallback: if Latin script and contains double vowels common in Oromo
        if any(pair in lower for pair in ("aa", "ee", "ii", "oo", "uu")):
            return "om"

        return "en"
