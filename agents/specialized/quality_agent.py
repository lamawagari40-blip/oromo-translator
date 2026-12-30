"""Quality check agent — validates neural translation output."""

from agents.config import (
    CONFIDENCE_THRESHOLD,
    MIN_LENGTH_RATIO,
    MAX_LENGTH_RATIO,
)


class QualityAgent:
    def check(self, source, translation, confidence=1.0):
        if not translation or not translation.strip():
            return False, "Empty translation"

        if confidence < CONFIDENCE_THRESHOLD:
            return False, f"Low confidence: {confidence:.2f}"

        ratio = len(translation) / max(len(source), 1)
        if ratio < MIN_LENGTH_RATIO or ratio > MAX_LENGTH_RATIO:
            return False, f"Suspicious length ratio: {ratio:.2f}"

        return True, "OK"
