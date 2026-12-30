# 🌳 Saiko — Trilingual Machine Translation

**Afaan Oromoo ↔ Amharic ↔ English**

A from-scratch PyTorch Neural Machine Translation (NMT) system built for a Computer Engineering Internship at Jimma University and EAII.

## 🔗 Live Links

- 🌐 Live App: https://saikoai.streamlit.app/
- 🤖 AI Model: https://huggingface.co/lwagari/saiko-lstm-model
- 📊 Dataset: https://huggingface.co/datasets/lwagari/saiko-data

## 🏗️ Architecture

- Type: Sequence-to-Sequence (Seq2Seq)
- Encoder: 2-Layer Bidirectional LSTM
- Attention: Bahdanau Attention (additive)
- Decoder: 2-Layer Unidirectional LSTM
- Vocabulary: 50,004 custom tokens
- Parameters: ~81.5 Million (built from zero)

## 🤖 Multi-Agent Layer

The `agents/` package organizes the translation pipeline:

- Language Detection Agent
- Dictionary Agent (42,739 canonical entries)
- Neural Translation Agent
- Quality Agent
- Evaluation Agent
- Language Tutor Agent
- Orchestrator coordinating all agents

## 📁 Repository Structure

```text
oromo-translator/
├── .streamlit/          # dark/gold theme config
├── 1_data/              # data scripts, sources, README
├── 2_preprocess/        # cleaning, tokenization, splitting
├── 3_train/             # training pipeline
├── 4_evaluate/          # metrics, error analysis, benchmarks
├── 5_serve/             # serving package
├── agents/              # multi-agent system
├── backend/             # ML backend (model, loaders, translate)
├── frontend/            # custom UI (components, pages, styles)
├── static/              # HTML snippets, images, icons
├── tests/               # unit + integration tests
├── docs/                # architecture, data, training, evaluation, deployment
├── artifacts/           # models, vocabularies, dictionaries, reports
├── streamlit_app.py     # entrypoint
├── style.css
├── requirements.txt
├── README.md
├── LICENSE
└── .gitignore
