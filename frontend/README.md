# frontend/ — Streamlit UI Layer

Custom user interface and page components for the Saiko translator.

## Files

| File | Purpose |
|---|---|
| `styles.py` | Inject custom CSS and load static HTML |
| `state.py` | Session state (src/tgt, recent translations) |
| `menu.py` | Top-right popover menu |
| `components.py` | Hero, translator form, footer |
| `pages/translation.py` | Main translation page wrapper |
| `pages/ai_assistant.py` | Interactive AI assistant page |
| `pages/language_tutor.py` | Language tips and explanations |
| `pages/statistics.py` | Recent translation stats |

## Live Entrypoint

`streamlit_app.py` imports:

```python
from frontend.styles import inject_css
from frontend.state import init_state
from frontend.menu import render_menu
from frontend.components import render_hero, render_translator, render_footer
