"""Noise removal — strip HTML, URLs, emails, emojis, verse numbers, stray punctuation."""

import re


def remove_noise(text):
    if not isinstance(text, str):
        return ""

    # HTML tags
    text = re.sub(r"<.*?>", "", text)

    # URLs
    text = re.sub(r"http\S+|www\.\S+", "", text)

    # Email addresses
    text = re.sub(r"\S+@\S+", "", text)

    # Emoji block (basic)
    text = re.sub(r"[\U0001F600-\U0001F64F]", "", text)

    # Verse/chapter numbers like 5:13 or 1:1-5
    text = re.sub(r"\b\d+:\d+(?:-\d+)?\b", " ", text)

    # Standalone numbers
    text = re.sub(r"\b\d+\b", " ", text)

    # Stray quotes, brackets, and repeated punctuation noise
    text = re.sub(r'["“”\'‘’\[\]\(\)\{\}]', " ", text)
    text = re.sub(r"[-–—:;]+", " ", text)

    # Control characters
    text = re.sub(r"[\x00-\x1F\x7F]", " ", text)

    # Collapse spaces
    text = re.sub(r"\s+", " ", text).strip()
    return text


if __name__ == "__main__":
    sample = '5:13 <b>Baga</b> "nagaan" - dhuftan! https://example.com 😀 42'
    print(remove_noise(sample))
