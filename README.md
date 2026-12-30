# 🌳 Saiko — Trilingual Machine Translation

**Afaan Oromoo ↔ Amharic ↔ English**

A from-scratch PyTorch Neural Machine Translation (NMT) system with a verifiable multi-agent pipeline, built for a Computer Engineering Internship at Jimma University and EAII.

## 🔗 Live Links

- 🌐 Live App: https://saikoai.streamlit.app/
- 🤖 Model & Dictionary: https://huggingface.co/lwagari/saiko-lstm-model
- 📊 Dataset: https://huggingface.co/datasets/lwagari/saiko-data
- 💻 GitHub: https://github.com/lamawagari40-blip/oromo-translator
- 🎨 Portfolio: https://lamawagari40-blip.github.io/lema-portfolio/

## 🏗️ Model Architecture

- Type: Sequence-to-Sequence (Seq2Seq)
- Encoder: 2-Layer Bidirectional LSTM (256 + 256 = 512)
- Attention: Bahdanau Attention (additive)
- Decoder: 2-Layer Unidirectional LSTM (256)
- Vocabulary: 50,004 custom word-level tokens
- Parameters: 81,391,188 (~81.4M, built from zero)
- Decoding guards: `<unk>` banning, script-banning mask, English blocklist for Oromo, gentle repetition penalty (`-0.5`), bigram blocking, confidence scoring

## 🔁 Verifiable Fallback Architecture

```text
Input → Normalize → Dictionary Engine → Partial Dictionary → Neural Fallback → Quality Check → Response + Execution Metadata
