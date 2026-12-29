"""SAiko — Streamlit entrypoint.

This file only wires together the frontend and backend packages:

    frontend/ → styles, state, menu, components (UI layer)
    backend/  → config, model, loaders, translate (ML layer)
"""

import streamlit as st

# ------------------------------------------------------------------
# 1. PAGE CONFIG  (must be the very first Streamlit call)
# ------------------------------------------------------------------
st.set_page_config(
    page_title="Saiko | Trilingual Machine Translation",
    page_icon="🌳",
    layout="centered",
    initial_sidebar_state="collapsed",
    menu_items={
        "About": (
            "Saiko — Trilingual Machine Translation · "
            "Lema Wagari · Jimma University ECE · EAII."
        ),
        "Get Help": "https://github.com/lamawagari40-blip/oromo-translator",
        "Report a bug": "https://github.com/lamawagari40-blip/oromo-translator/issues",
    },
)

# ------------------------------------------------------------------
# 2. IMPORTS  (frontend + backend packages)
# ------------------------------------------------------------------
from frontend.styles import inject_css
from frontend.state import init_state
from frontend.menu import render_menu
from frontend.components import render_hero, render_translator, render_footer
from backend.loaders import load_model

# ------------------------------------------------------------------
# 3. RENDER  (frontend setup)
# ------------------------------------------------------------------
inject_css()
init_state()
render_menu()
render_hero()

# ------------------------------------------------------------------
# 4. LOAD  (backend)
# ------------------------------------------------------------------
try:
    model, vocab = load_model()
except Exception as e:
    st.error(f"Model loading failed. Error: {e}")
    model, vocab = None, None

# ------------------------------------------------------------------
# 5. MAIN UI
# ------------------------------------------------------------------
render_translator(model, vocab)
render_footer()
