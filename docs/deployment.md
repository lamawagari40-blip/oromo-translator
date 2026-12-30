# Deployment

Saiko is deployed on Streamlit Community Cloud and uses Hugging Face Hub for model and data storage.

## Live Links

- **App:** https://saikoai.streamlit.app/
- **Model:** https://huggingface.co/lwagari/saiko-lstm-model
- **Dataset:** https://huggingface.co/datasets/lwagari/saiko-data

## Streamlit Cloud

- Entrypoint: `streamlit_app.py`
- Runtime: Python + CPU PyTorch
- Secrets / config: none required for public model download
- Reboot instructions: share.streamlit.io → app → ⋮ → Reboot

## Hugging Face

- `lstm_trilingual.pt` — inference weights (~326 MB)
- `vocab_trilingual.pkl` — vocabulary
- `hybrid_dict_optimized.json` — 42,739 canonical dictionary entries

## Local Run

```bash
git clone https://github.com/lamawagari40-blip/oromo-translator
cd oromo-translator
pip install -r requirements.txt
streamlit run streamlit_app.py
