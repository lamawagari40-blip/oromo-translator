"""Translation page — main translation UI component."""

from frontend.components import render_translator


def render(model, vocab):
    """Render the translation page."""
    render_translator(model, vocab)
