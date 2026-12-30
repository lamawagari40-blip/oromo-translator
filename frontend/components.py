"""Frontend components — hero, translation UI with execution report, footer."""

import streamlit as st

from frontend.styles import get_hero_html, get_footer_html
from frontend.state import swap_langs, clear_input, add_recent
from backend.config import LANGS, LANG_NAME
from agents import TranslationOrchestrator

orchestrator = TranslationOrchestrator()

# Add Auto Detect option for the source language only
SRC_LANGS = ["auto"] + LANGS
LANG_NAME_WITH_AUTO = {**LANG_NAME, "auto": "Auto Detect"}


def render_hero():
    """Render the hero banner from static/hero.html (fallback: inline HTML)."""
    hero_html = get_hero_html()
    if hero_html:
        st.markdown(hero_html, unsafe_allow_html=True)
    else:
        st.markdown('<h1 class="title-text">🌳 Saiko</h1>', unsafe_allow_html=True)
        st.markdown('<p class="welcome-text">Baga Nagaan Dhuftan!</p>', unsafe_allow_html=True)
        st.markdown('<p class="subtitle-text">Trilingual Machine Translation</p>', unsafe_allow_html=True)


def render_translator(model, vocab):
    """Render the main translation UI (language pickers, input, translate button)."""
    col1, col2 = st.columns(2)
    with col1:
        src = st.selectbox(
            "From",
            SRC_LANGS,
            format_func=lambda x: LANG_NAME_WITH_AUTO[x],
            key="src",
        )
    with col2:
        tgt = st.selectbox("To", LANGS, format_func=lambda x: LANG_NAME[x], key="tgt")

    s1, s2 = st.columns([1, 1])
    with s1:
        st.button("⇄ Swap Languages", on_click=swap_langs, use_container_width=True, type="secondary")
    with s2:
        st.button("🗑 Clear", on_click=clear_input, use_container_width=True, type="secondary")

    text = st.text_area(
        "Input text",
        placeholder="Enter text to translate...",
        height=150,
        key="input_text",
    )

    if st.button("Translate 🚀", type="primary"):
        if not text.strip():
            st.warning("Please enter some text to translate.")
        elif src != "auto" and src == tgt:
            st.info("Source and target languages are the same.")
        elif model is None:
            st.error("Model failed to load. Please reboot the app.")
        else:
            with st.spinner("Saiko is translating..."):
                try:
                    agent_result = orchestrator.run(
                        model=model,
                        vocab=vocab,
                        text=text,
                        src=src,
                        tgt=tgt,
                    )
                    result = agent_result["text"]
                    confidence = agent_result["confidence"]
                    detected_src = agent_result["src"]
                    source = agent_result.get("source", "unknown")
                    ok = agent_result.get("ok", True)
                    reason = agent_result.get("reason", "")
                    meta = agent_result.get("meta", {})

                    if source == "failed":
                        st.error(result)
                    else:
                        st.success(result)

                    if src == "auto":
                        st.caption(f"Detected language: {LANG_NAME.get(detected_src, detected_src)}")

                    st.caption(f"Confidence: {confidence:.1f}%")
                    st.caption(f"Translation engine: {source}")

                    # Quality / fallback warning
                    if source == "neural_model" and not ok:
                        st.warning(
                            f"Neural model is still training ({reason}). "
                            "Dictionary translations are 100% accurate."
                        )
                    elif source == "failed":
                        st.error(
                            f"Translation failed ({reason}). Please try a different sentence."
                        )

                    # Execution report (professional metadata)
                    with st.expander("🔍 Translation execution report"):
                        st.write(f"**Direction:** {meta.get('direction', f'{detected_src}->{tgt}')}")
                        st.write(f"**Engine:** {meta.get('engine', source)}")
                        st.write(f"**Dictionary match:** {meta.get('dictionary_match', False)}")
                        st.write(f"**Model invoked:** {meta.get('model_invoked', False)}")
                        st.write(f"**Inference latency:** {meta.get('inference_ms', 0.0)} ms")
                        st.write(f"**Quality check:** {'OK' if ok else reason}")

                    add_recent(detected_src, tgt, text, result, confidence)
                    with st.expander("📋 Copy output"):
                        st.code(result, language=None)
                except Exception as e:
                    st.error(f"Translation error: {e}")


def render_footer():
    """Render the footer from static/footer.html."""
    footer_html = get_footer_html()
    if footer_html:
        st.markdown(footer_html, unsafe_allow_html=True)
