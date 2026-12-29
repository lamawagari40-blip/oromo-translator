"""Noise removal — strip HTML, URLs, emails, emojis, and control characters."""

import re


def remove_noise(text):
    """Remove common noise from raw text.

    Removes:
        - HTML tags           <b>...</b>
        - URLs                http://..., www....
        - Email addresses     foo@bar.com
        - Emojis              😀-🙏 (U+1F600–U+1F64F)
    """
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

    # Extra control characters (tabs, newlines, null, etc.)
    text = re.sub(r"[\x00-\x1F\x7F]", " ", text)

    return text.strip()


if __name__ == "__main__":
    sample = "Baga nagaan <b>dhuftan</b>! Check https://example.com or a@b.com 😀"
    print(remove_noise(sample))
