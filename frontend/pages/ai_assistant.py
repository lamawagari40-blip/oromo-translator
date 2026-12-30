"""AI Assistant page — interactive helper using the agent layer."""

import streamlit as st

from agents import TranslationOrchestrator


def render(model, vocab):
    """Render the AI assistant page."""
    st.subheader("AI Assistant")
    text = st.text_area("Ask or enter text to translate:", key="assistant_input")

    if st.button("Run Assistant", key="assistant_run"):
        if not text.strip():
            st.warning("Please enter some text.")
            return

        orchestrator = TranslationOrchestrator()
        result = orchestrator.run(
            model=model,
            vocab=vocab,
            text=text,
            src="auto",
            tgt="en",
        )
        st.success(result["text"])
        st.caption(f"Detected/Source: {result.get('src')}")
        st.caption(f"Agent source: {result.get('source', 'unknown')}")
        st.caption(f"Confidence: {result.get('confidence', 0.0):.1f}%")
