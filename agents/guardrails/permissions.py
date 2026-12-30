"""Permissions guardrail — restricts which actions agents may perform."""

ALLOWED_LANGS = {"om", "am", "en"}
MAX_INPUT_LENGTH = 1000


def is_allowed_lang(lang):
    return lang in ALLOWED_LANGS


def is_allowed_input(text):
    if not isinstance(text, str):
        return False
    return 0 < len(text.strip()) <= MAX_INPUT_LENGTH
