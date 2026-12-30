# 🌳 Saiko — Trilingual Machine Translation

**Afaan Oromoo ↔ Amharic ↔ English**

A from-scratch PyTorch Neural Machine Translation (NMT) system with a multi-agent pipeline, built for a Computer Engineering Internship at Jimma University and EAII.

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
- Decoding guards: `<unk>` banning, script-banning mask, English-block for Oromo, gentle repetition penalty, bigram blocking, confidence scoring

## 📊 Data Engineering

- Raw aligned pairs: 1,652,398
- Noisy / `<unk>` pairs removed: 147,165
- Cleaned aligned pairs: **1,505,233**
- Sources: MT560 (Hugging Face), HornMT, English-Pivot synthesis
- Cleaning: ftfy Unicode normalization, HTML/URL/emoji/verse-number removal, deduplication, digit-ratio filter, length-ratio filtering
- Routing tag distribution: `<2en>` 752,833 · `<2am>` 607,880 · `<2om>` 144,520

## 🤖 Multi-Agent Layer (`agents/`)

- Language Detection Agent (Amharic Ethiopic, Oromo patterns, English + Latin transliteration hints)
- Dictionary Agent (1,395,729 aligned entries)
- Translation Agent (custom PyTorch Seq2Seq neural fallback)
- Quality Agent (confidence threshold 50.0, length ratio 0.3–3.0)
- Evaluation Agent
- Language Tutor Agent
- Orchestrator (`TranslationOrchestrator`) coordinating detection → dictionary → neural → quality

## 📚 Hybrid Dictionary (Optimized)

- **1,395,729 aligned entries** stored in SQLite (`hybrid_dict_optimized_large.db`, ~434.6 MB) on Hugging Face
- Built from an initial **1,932,024-entry** mined DB, filtered to sentences ≤ 20 words for fast Streamlit Cloud boot
- Covers 6 directions: `om|en`, `en|om`, `am|en`, `en|am`, `om|am`, `am|om`
- Includes:
  - 42,739 curated canonical entries
  - 117,622 English-pivot `om↔am` pairs
  - MT560 Oromo–English + Amharic–English pairs (forward + reverse)
  - Curated everyday conversational phrasebook
- Memory-safe disk-backed `SQLiteDict` loader (`backend/loaders.py`)
- Robustness: 200/200 = 100% on case/punctuation perturbation tests

### Dictionary Example (`eg`)

| Direction | Input | Output | Confidence | Source |
|---|---|---|---|---|
| `en → om` | `The children are playing outside` | `Ijoolleen ala tapha jiru` | `100.0%` | `dictionary` |
| `en → om` | `I drink water` | `Ani bishaan nan dhuga` | `100.0%` | `dictionary` |
| `om → en` | `Ani bishaan nan dhuga` | `I drink water` | `100.0%` | `dictionary` |
| `en → am` | `The man is in the house` | `ሰውየው በቤት ውስጥ ነው` | `100.0%` | `dictionary` |
| `en → am` | `I like to drink coffee` | `ቡና መጠጣት እወዳለሁ` | `100.0%` | `dictionary` |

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
