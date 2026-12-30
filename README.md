# 🌳 Saiko — Trilingual Machine Translation

**Afaan Oromoo ↔ Amharic ↔ English**

A from-scratch PyTorch Neural Machine Translation (NMT) system with a multi-agent pipeline, built for a Computer Engineering Internship at Jimma University and EAII.

## 🔗 Live Links

- 🌐 Live App: https://saikoai.streamlit.app/
- 🤖 Model & Dictionary: https://huggingface.co/lwagari/saiko-lstm-model
- 📊 Dataset: https://huggingface.co/datasets/lwagari/saiko-data
- 💻 GitHub: https://github.com/lamawagari40-blip/oromo-translator

## 🏗️ Model Architecture

- Type: Sequence-to-Sequence (Seq2Seq)
- Encoder: 2-Layer Bidirectional LSTM
- Attention: Bahdanau Attention (additive)
- Decoder: 2-Layer Unidirectional LSTM
- Vocabulary: 50,004 custom word-level tokens
- Parameters: 81,391,188 (~81.4M, built from zero)
- Decoding guards: `<unk>` banning, script-banning mask, repetition/bigram blocking, confidence scoring

## 📊 Data Engineering

- Cleaned aligned pairs: **1,505,233** (from 1,652,398 raw aligned pairs after removing 147,165 noisy/`<unk>` pairs)
- Sources: MT560 (Hugging Face), HornMT, English-Pivot synthesis
- Cleaning: ftfy Unicode normalization, HTML/URL/emoji/verse-number removal, deduplication, digit-ratio filter, length-ratio filtering

## 🤖 Multi-Agent Layer (`agents/`)

- Language Detection Agent (Amharic Ethiopic, Oromo patterns, English + Latin transliteration hints)
- Dictionary Agent (505,653 aligned entries)
- Translation Agent (custom PyTorch Seq2Seq neural fallback)
- Quality Agent (confidence threshold + length-ratio check)
- Evaluation Agent
- Language Tutor Agent
- Orchestrator (`TranslationOrchestrator`) coordinating detection → dictionary → neural → quality

## 📚 Hybrid Dictionary

- **505,653 aligned entries** stored in SQLite (`hybrid_dict_million.db`, 147 MB) on Hugging Face
- Covers 6 directions: `om|en`, `en|om`, `am|en`, `en|am`, `om|am`, `am|om`
- Includes 42,739 curated entries + 34,932 English-pivot `om↔am` pairs + everyday phrasebook + cleaned corpus pairs
- Disk-backed `SQLiteDict` loader (memory-safe for Streamlit Cloud)
- Robustness: 200/200 = 100% on case/punctuation perturbation tests

## 📁 Repository Structure

```text
oromo-translator/
├── .streamlit/          # dark/gold theme config
├── 1_data/              # data download, alignment, validation scripts
├── 2_preprocess/        # cleaning, tokenization, splitting, metadata
├── 3_train/             # training loop, loss, optimizer, scheduler, checkpoint
├── 4_evaluate/          # metrics, error analysis, confidence, benchmark
├── 5_serve/             # serving package (predict, inference, dictionary, router)
├── agents/              # multi-agent system (core, specialized, tools, memory, workflows, prompts, guardrails)
├── backend/             # ML backend (config, model, loaders, translate)
├── frontend/            # custom UI (components, menu, state, styles, pages/)
├── static/              # HTML snippets, images, icons
├── tests/               # unit + integration tests
├── docs/                # architecture, pipeline, training, evaluation, deployment
├── artifacts/           # models, vocabularies, dictionaries, reports
├── streamlit_app.py     # thin Streamlit entrypoint
├── style.css
├── requirements.txt
├── README.md
├── LICENSE
└── .gitignore
