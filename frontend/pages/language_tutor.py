"""Language Tutor page — simple language tips and explanations."""

import streamlit as st

from agents.specialized.language_tutor_agent import LanguageTutorAgent


def render():
    """Render the language tutor page."""
    st.subheader("Language Tutor")
    lang = st.selectbox("Choose language:", ["om", "am", "en"], key="tutor_lang")
    text = st.text_input("Enter a word or phrase:", key="tutor_text")

    if st.button("Explain", key="tutor_run"):
        tutor = LanguageTutorAgent()
        info = tutor.explain(text, lang=lang)
        st.info(info["tip"])
        st.caption(f"Language: {info['language']}")
