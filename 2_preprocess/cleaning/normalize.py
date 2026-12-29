"""Text normalization — Unicode, whitespace, punctuation.

Steps (matches the training-time cleaning pipeline):
    1. ftfy.fix_text       — repair mojibake / broken encodings
    2. unicodedata.normalize("NFC") — canonical Unicode form
    3. collapse invisible characters + whitespace
    4. normalize smart quotes, dashes, ellipsis
"""

import re
import unicodedata
import ftfy


def normalize_unicode(text):
    """Repair broken encodings and normalize to NFC."""
    if not isinstance(text, str):
        return ""
    text = ftfy.fix_text(text)
    return unicodedata.normalize("NFC", text)


def clean_whitespace(text):
    """Collapse zero-width chars, tabs, newlines, extra spaces."""
    text = re.sub(r"[\u200b\u200c\u200d\xa0\t\n\r]+", " ", text)
    return re.sub(r"\s+", " ", text).strip()


def normalize_punct(text):
    """Normalize curly quotes, dashes, ellipsis."""
    text = text.replace("“", '"').replace("”", '"')
    text = text.replace("‘", "'").replace("’", "'")
    text = text.replace("—", "-").replace("–", "-").replace("…", "...")
    return text


def normalize(text):
    """Full normalization pipeline: Unicode + whitespace + punctuation."""
    text = normalize_unicode(text)
    text = clean_whitespace(text)
    text = normalize_punct(text)
    return clean_whitespace(text)


if __name__ == "__main__":
    sample = "Baga  nagaan\u00a0dhuftan “friend” …"
    print(normalize(sample))
