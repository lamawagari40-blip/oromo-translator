"""Top-right vertical menu — About, Recent Translate, Stats, Links, Help."""

import streamlit as st

from frontend.styles import get_about_html


def render_menu():
    """Render the top-right popover menu (falls back to expander if unsupported)."""
    if not hasattr(st, "popover"):
        with st.expander("⋮ Menu"):
            _menu_body()
        return
    with st.popover("⋮ Menu"):
        _menu_body()


def _menu_body():
    about_html = get_about_html()

    # ---------- About App (loaded from static/about.html) ----------
    with st.expander("ℹ️ About App", expanded=False):
        if about_html:
            st.markdown(about_html, unsafe_allow_html=True)
        else:
            st.markdown(
                "**Saiko** — 81,391,188 params · 50,004 vocab · 42,739 dictionary"
            )

    # ---------- Recent Translate ----------
    with st.expander("🕘 Recent Translate", expanded=False):
        hist = st.session_state.get("recent_translations", [])
        if not hist:
            st.caption("No translations yet. Translate something to see it here.")
        else:
            for item in hist:
                st.markdown(
                    f"""
<div class="recent-item">
  <span class="recent-dir">{item['src']} → {item['tgt']}</span>
  <span class="recent-conf">{item['conf']}% · {item['time']}</span>
  <div class="recent-in">📝 {item['input']}</div>
  <div class="recent-out">✅ {item['output']}</div>
</div>
""",
                    unsafe_allow_html=True,
                )
            if st.button("Clear recent history", key="clear_hist", type="secondary"):
                st.session_state["recent_translations"] = []
                st.rerun()

    # ---------- Stats ----------
    with st.expander("📊 Stats", expanded=False):
        st.markdown(
            """
| Item | Value |
|---|---|
| Trainable parameters | **81,391,188** |
| Vocabulary | **50,004** |
| Dataset | **1,652,398** pairs |
| Dictionary | **42,739** entries |
| Directions | 6 |
| Architecture | Bi-LSTM + Bahdanau + Uni-LSTM |
| Training | Adam 1e-4 · B=64 · TF 35→20% |
| Special IDs | pad 0 · sos 1 · eos 2 · unk 3 · `<2om>` 4 · `<2am>` 5 · `<2en>` 6 |
"""
        )

    # ---------- Links ----------
    with st.expander("🔗 Links", expanded=False):
        st.markdown(
            """
- 🌐 **Live App:** https://saikoai.streamlit.app/
- 💻 **GitHub:** https://github.com/lamawagari40-blip/oromo-translator
- 🤖 **Hugging Face Model:** https://huggingface.co/lwagari/saiko-lstm-model
- 📊 **Hugging Face Dataset:** https://huggingface.co/datasets/lwagari/saiko-data
- 🌍 **Portfolio:** https://lamawagari40-blip.github.io/lema-portfolio/
"""
        )

    # ---------- Help ----------
    with st.expander("❓ Help / How to Use", expanded=False):
        st.markdown(
            """
1. Choose **From** and **To** languages (6 directions available)
2. Type your sentence in **Input text**
3. Click **Translate 🚀**
4. Read the result + confidence:
   - **100.0%** → dictionary hit (guaranteed)
   - **~16–32%** → neural fallback (model still training)
5. Use **⇄ Swap** to flip direction, **🗑 Clear** to reset

If output says *"Model is still training"* → the neural fallback returned low-quality output and was rejected.
"""
        )
