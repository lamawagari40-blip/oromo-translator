"""Advanced Language Detection Agent for Afaan Oromoo, Amharic, and English."""

import re


class LanguageDetectionAgent:
    # Common Afaan Oromoo function words & patterns
    OROMO_WORDS = {
        "akkam", "nagaan", "dhuftan", "barnoota", "galatoomi", "keessa",
        "irraa", "mana", "nama", "waan", "kana", "sana", "jira", "jirtu",
        "tokko", "lama", "sadii", "booda", "dura", "gara", "irra", "waliin",
        "hin", "kan", "fi", "yoo", "akka", "malee", "ture", "ta'a", "nuti",
        "isini", "isaan", "anuu", "sii", "koo", "kee", "keenya", "keessan"
    }

    # Common English function words
    ENGLISH_WORDS = {
        "the", "is", "are", "am", "was", "were", "be", "been", "being",
        "how", "what", "where", "when", "why", "who", "which", "hello",
        "hi", "good", "morning", "evening", "please", "thank", "you",
        "yes", "no", "and", "or", "but", "for", "with", "from", "to",
        "in", "on", "at", "of", "this", "that", "these", "those", "i",
        "we", "they", "he", "she", "it", "my", "your", "our", "their"
    }

    # Amharic Latin transliteration hints (common words typed in Latin)
    AMHARIC_LATIN_HINTS = {
        "salam", "selam", "tena", "tena yistilign", "ameseginalehu",
        "dehna", "dehna neh", "dehna neh?", "indet", "indet neh",
        "ewnet", "wedi", "bet", "eneg", "le", "be", "ke"
    }

    def detect(self, text: str) -> str:
        text = text.strip()
        if not text:
            return "en"

        # 1. Ethiopic script => Amharic
        if re.search(r"[\u1200-\u137F]", text):
            return "am"

        lower = text.lower()
        words = re.findall(r"[a-zA-Z']+", lower)

        # 2. Check Amharic Latin transliteration
        for hint in self.AMHARIC_LATIN_HINTS:
            if hint in lower:
                return "am"

        # 3. Score Oromo vs English
        oromo_score = sum(1 for w in words if w in self.OROMO_WORDS)
        english_score = sum(1 for w in words if w in self.ENGLISH_WORDS)

        # Oromo double-vowel pattern bonus (aa, ee, ii, oo, uu)
        if re.search(r"(aa|ee|ii|oo|uu)", lower):
            oromo_score += 1

        if oromo_score > english_score:
            return "om"
        if english_score > oromo_score:
            return "en"

        # Fallback: if Latin characters and no strong signal, default to English
        return "en"
