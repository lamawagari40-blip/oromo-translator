"""Frontend state — session state, swap, clear, recent-translate history."""

import time
import streamlit as st

from backend.config import LANGS, LANG_NAME


def init_state():
    """Initialize session-state keys with safe defaults (run once per session)."""
    st.session_state.setdefault("src", "om")
    st.session_state.setdefault("tgt", "en")
    st.session_state.setdefault("input_text", "")
    st.session_state.setdefault("recent_translations", [])


def swap_langs():
    """Swap the From and To language selectors."""
    st.session_state["src"], st.session_state["tgt"] = (
        st.session_state["tgt"],
        st.session_state["src"],
    )


def clear_input():
    """Clear the input text area."""
    st.session_state["input_text"] = ""


def add_recent(src, tgt, inp, out, conf):
    """Insert a new translation at the top of the recent history (max 15)."""
    hist = st.session_state["recent_translations"]
    hist.insert(
        0,
        {
            "src": LANG_NAME.get(src, src),
            "tgt": LANG_NAME.get(tgt, tgt),
            "input": inp,
            "output": out,
            "conf": round(float(conf), 1),
            "time": time.strftime("%H:%M:%S"),
        },
    )
    st.session_state["recent_translations"] = hist[:15]
