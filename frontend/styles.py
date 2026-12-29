"""Frontend styling — loads external style.css and HTML snippets.

Files used (must exist in the repository):
    style.css               (at repo root)
    static/hero.html
    static/about.html
    static/footer.html
"""

import os
import streamlit as st

# Repository base directory (one level above frontend/)
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
STATIC_DIR = os.path.join(BASE_DIR, "static")


def read_text(path):
    """Read a text file; return empty string if it does not exist."""
    try:
        with open(path, "r", encoding="utf-8") as f:
            return f.read()
    except FileNotFoundError:
        return ""


def inject_css():
    """Inject the external style.css into the Streamlit page."""
    css = read_text(os.path.join(BASE_DIR, "style.css"))
    if css:
        st.markdown(f"<style>{css}</style>", unsafe_allow_html=True)


def get_hero_html():
    """Return the hero section HTML snippet."""
    return read_text(os.path.join(STATIC_DIR, "hero.html"))


def get_about_html():
    """Return the about box HTML snippet."""
    return read_text(os.path.join(STATIC_DIR, "about.html"))


def get_footer_html():
    """Return the footer HTML snippet."""
    return read_text(os.path.join(STATIC_DIR, "footer.html"))
