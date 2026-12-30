"""Prompt templates for specialized agents."""

TRANSLATION_AGENT_PROMPT = (
    "Translate the following text faithfully from {src} to {tgt}."
)

QUALITY_AGENT_PROMPT = (
    "Check whether this translation is accurate, complete, and natural."
)

DICTIONARY_AGENT_PROMPT = (
    "Look up the exact meaning of the given phrase in the dictionary."
)
