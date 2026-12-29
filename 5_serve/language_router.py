"""Language routing — map language codes to target tags for the model."""

LANGS = ["om", "am", "en"]
LANG_NAME = {"om": "Afaan Oromoo", "am": "አማርኛ", "en": "English"}

LANG_TO_TAG = {"om": "<2om>", "am": "<2am>", "en": "<2en>"}

DIRECTIONS = ["om|en", "en|om", "am|en", "en|am", "om|am", "am|om"]


def tag_for(lang):
    """Return the routing tag for a language code (e.g. 'en' -> '<2en>')."""
    return LANG_TO_TAG.get(lang, "<2en>")


def is_supported(src, tgt):
    return f"{src}|{tgt}" in DIRECTIONS
