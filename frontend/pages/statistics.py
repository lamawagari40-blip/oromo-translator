"""Statistics page — simple recent translation history and counts."""

import streamlit as st


def render():
    """Render the statistics page."""
    st.subheader("Statistics")
    recent = st.session_state.get("recent_translations", [])

    if not recent:
        st.info("No translations yet.")
        return

    st.metric("Total recent translations", len(recent))

    for item in recent:
        st.write(
            f"{item.get('time', '')} | {item.get('src', '')} → {item.get('tgt', '')} | "
            f"{item.get('input', '')} → {item.get('output', '')} "
            f"({item.get('conf', 0)}%)"
        )
