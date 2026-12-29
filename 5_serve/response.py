"""Standard response object for a translation call."""

from dataclasses import dataclass, asdict


@dataclass
class TranslationResponse:
    source_text: str
    source_lang: str
    target_lang: str
    translation: str
    confidence: float
    source: str        # 'dictionary' | 'neural'

    def to_dict(self):
        return asdict(self)
