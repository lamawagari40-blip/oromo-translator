# Deployment

Saiko is deployed on **Streamlit Community Cloud** and uses **Hugging Face Hub** for model, vocabulary, dataset, and dictionary storage.

## Live Links

- **App:** https://saikoai.streamlit.app/
- **Model & Dictionary:** https://huggingface.co/lwagari/saiko-lstm-model
- **Dataset:** https://huggingface.co/datasets/lwagari/saiko-data
- **Code:** https://github.com/lamawagari40-blip/oromo-translator
- **Portfolio:** https://lamawagari40-blip.github.io/lema-portfolio/

## Streamlit Cloud

- Entrypoint: `streamlit_app.py`
- Runtime: Python + CPU PyTorch
- Caching: `@st.cache_resource` used for model, vocab, and SQLite dictionary so they load once per session
- Memory-safe dictionary: `SQLiteDict` queries `hybrid_dict_million.db` on disk instead of loading 505k entries into RAM
- Theme: `.streamlit/config.toml` (`#FFCC00`, `#0E1117`, `#1E2329`, `#FFFFFF`)
- Reboot: share.streamlit.io → app → `⋮` → Reboot app

## Hugging Face Assets

### Model Repo: `lwagari/saiko-lstm-model`
| File | Size | Purpose |
|---|---|---|
| `lstm_trilingual.pt` | ~326 MB | Inference weights (state_dict) |
| `kaggle_checkpoint.pt` | ~977 MB | Heavy training resume checkpoint |
| `vocab_trilingual.pkl` | ~1.24 MB | 50,004-token vocabulary |
| `hybrid_dict_million.db` | ~147 MB | 505,653-entry SQLite hybrid dictionary |
| `hybrid_dict_optimized.json` | ~5.6 MB | 42,739-entry fallback dictionary |

### Dataset Repo: `lwagari/saiko-data`
| File | Purpose |
|---|---|
| `lstm_trilingual_data_clean.pkl` | 1,505,233 cleaned aligned pairs |
| `lstm_trilingual_data.pkl` | Original 1,652,398 aligned pairs |

## Model & Dictionary Loading

- `backend/loaders.py` downloads model, vocab, and dictionary from Hugging Face
- `_VocabUnpickler` resolves `__main__.Vocab` → `backend.model.Vocab`
- `SQLiteDict` wraps `hybrid_dict_million.db` for `in`, `[]`, and `.get()` lookups
- Automatic fallback to `hybrid_dict_optimized.json` if SQLite download fails

## Local Run

```bash
git clone https://github.com/lamawagari40-blip/oromo-translator
cd oromo-translator
pip install -r requirements.txt
streamlit run streamlit_app.py
