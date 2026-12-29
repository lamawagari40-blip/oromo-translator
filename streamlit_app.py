import streamlit as st
import torch
import torch.nn as nn
import torch.nn.functional as F
import pickle
import re
import json
from huggingface_hub import hf_hub_download

# --- 1. PAGE CONFIGURATION ---
st.set_page_config(
    page_title="Saiko | Trilingual Machine Translation",
    page_icon="🌳",
    layout="centered",
    initial_sidebar_state="collapsed",
    menu_items={
        "About": """
        ### 🌳 Saiko — Trilingual Machine Translation

        **Afaan Oromoo ↔ Amharic ↔ English** (6 directions)

        - 100% custom PyTorch — no pre-trained weights
        - 81,391,188 trainable parameters
        - 50,004 custom vocabulary
        - Hybrid engine: 42,739-entry canonical dictionary + neural fallback
        - Built by **Lema Wagari** — Jimma University ECE · EAII AI Intern
        """,
        "Get Help": "https://github.com/lamawagari40-blip/oromo-translator",
        "Report a bug": "https://github.com/lamawagari40-blip/oromo-translator/issues",
    },
)

# --- 2. CUSTOM CSS ---
st.markdown("""
    <style>
    #MainMenu {visibility: hidden;}
    footer {visibility: hidden;}
    header {visibility: hidden;}
    .stApp { background-color: #0E1117 !important; }
    .block-container { padding-top: 2rem !important; }
    .title-text {
        font-size: 3.5rem !important;
        font-weight: 900 !important;
        background: -webkit-linear-gradient(45deg, #006633, #FFCC00);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        text-align: center;
        margin-bottom: 0px;
    }
    .welcome-text {
        text-align: center;
        font-size: 1.4rem;
        font-weight: 600;
        color: #CE1126;
        margin-bottom: 5px;
    }
    .subtitle-text {
        text-align: center;
        font-size: 1rem;
        color: #A0AAB2;
        margin-bottom: 40px;
    }
    .stButton>button {
        width: 100%;
        background: linear-gradient(90deg, #006633 0%, #FFCC00 50%, #CE1126 100%);
        color: white;
        font-weight: 800;
        font-size: 1.1rem;
        border-radius: 10px;
        padding: 0.7rem 1rem;
        border: none;
        transition: all 0.3s ease;
    }
    .stButton>button:hover {
        transform: scale(1.02);
        box-shadow: 0px 6px 20px rgba(255, 204, 0, 0.4);
    }
    div[data-testid="stPopover"] button {
        background-color: #1E293B !important;
        color: #E2E8F0 !important;
        border: 1px solid #334155 !important;
        border-radius: 8px !important;
        font-weight: 700 !important;
    }
    </style>
""", unsafe_allow_html=True)

# ============================================================
# 3. MODEL CLASSES
# ============================================================
device = torch.device("cpu")

class Vocab:
    def __init__(self, sentences=None, min_freq=10):
        self.word2id = {}
        self.id2word = {}
    def encode(self, text):
        tokens = [self.word2id.get(w, self.word2id.get("<unk>", 3))
                  for w in str(text).strip().split()]
        return [self.word2id.get("<sos>", 1)] + tokens + [self.word2id.get("<eos>", 2)]

class Encoder(nn.Module):
    def __init__(self, input_dim, emb_dim, enc_hid_dim, dec_hid_dim, dropout):
        super().__init__()
        self.embedding = nn.Embedding(input_dim, emb_dim)
        self.rnn = nn.LSTM(emb_dim, enc_hid_dim, num_layers=2, bidirectional=True,
                           batch_first=True, dropout=dropout)
        self.fc = nn.Linear(enc_hid_dim * 2, dec_hid_dim)
        self.dropout = nn.Dropout(dropout)
    def forward(self, src):
        embedded = self.dropout(self.embedding(src))
        outputs, (hidden, cell) = self.rnn(embedded)
        hidden = torch.tanh(self.fc(torch.cat((hidden[-2,:,:], hidden[-1,:,:]), dim=1)))
        return outputs, hidden

class Attention(nn.Module):
    def __init__(self, enc_hid_dim, dec_hid_dim):
        super().__init__()
        self.attn = nn.Linear((enc_hid_dim * 2) + dec_hid_dim, dec_hid_dim)
        self.v = nn.Linear(dec_hid_dim, 1, bias=False)
    def forward(self, hidden, encoder_outputs):
        batch_size, src_len = encoder_outputs.shape[0], encoder_outputs.shape[1]
        hidden = hidden.unsqueeze(1).repeat(1, src_len, 1)
        energy = torch.tanh(self.attn(torch.cat((hidden, encoder_outputs), dim=2)))
        return F.softmax(self.v(energy).squeeze(2), dim=1)

class Decoder(nn.Module):
    def __init__(self, output_dim, emb_dim, enc_hid_dim, dec_hid_dim, dropout, attention):
        super().__init__()
        self.output_dim = output_dim
        self.attention = attention
        self.embedding = nn.Embedding(output_dim, emb_dim)
        self.rnn = nn.LSTM((enc_hid_dim * 2) + emb_dim, dec_hid_dim, num_layers=2,
                           batch_first=True, dropout=dropout)
        self.fc_out = nn.Linear((enc_hid_dim * 2) + dec_hid_dim + emb_dim, output_dim)
        self.dropout = nn.Dropout(dropout)
    def forward(self, input, hidden, cell, encoder_outputs):
        input = input.unsqueeze(1)
        embedded = self.dropout(self.embedding(input))
        a = self.attention(hidden[-1], encoder_outputs).unsqueeze(1)
        weighted = torch.bmm(a, encoder_outputs)
        rnn_input = torch.cat((weighted, embedded), dim=2)
        output, (hidden, cell) = self.rnn(rnn_input, (hidden, cell))
        prediction = self.fc_out(torch.cat((output.squeeze(1), weighted.squeeze(1),
                                            embedded.squeeze(1)), dim=1))
        return prediction, hidden, cell

class Seq2Seq(nn.Module):
    def __init__(self, encoder, decoder, device):
        super().__init__()
        self.encoder = encoder
        self.decoder = decoder
        self.device = device

# ============================================================
# 4. LOADERS
# ============================================================
@st.cache_resource(show_spinner="Loading Saiko AI from Hugging Face...")
def load_model():
    vocab_path = hf_hub_download(repo_id="lwagari/saiko-lstm-model", filename="vocab_trilingual.pkl")
    model_path = hf_hub_download(repo_id="lwagari/saiko-lstm-model", filename="lstm_trilingual.pt")
    with open(vocab_path, "rb") as f:
        vocab = pickle.load(f)
    INPUT_DIM = OUTPUT_DIM = len(vocab.word2id)
    attn = Attention(256, 256)
    enc = Encoder(INPUT_DIM, 256, 256, 256, 0.1)
    dec = Decoder(OUTPUT_DIM, 256, 256, 256, 0.1, attn)
    model = Seq2Seq(enc, dec, device).to(device)
    model.load_state_dict(torch.load(model_path, map_location=device))
    model.eval()
    return model, vocab

@st.cache_resource(show_spinner="Loading Dictionary (42,739 entries)...")
def load_hybrid_dict():
    try:
        dict_path = hf_hub_download(repo_id="lwagari/saiko-lstm-model",
                                    filename="hybrid_dict_optimized.json")
        with open(dict_path, "r", encoding="utf-8") as f:
            return json.load(f)
    except Exception:
        return {}

# ============================================================
# 5. TRANSLATION LOGIC (unchanged, with space-collapse fix)
# ============================================================
def translate(model, vocab, sentence, src_lang, tgt_lang):
    HYBRID_DB = load_hybrid_dict()

    # Normalize input (canonical form)
    clean_input = sentence.lower().strip()
    clean_input = re.sub(r"[^\w\s]", "", clean_input)
    clean_input = re.sub(r"\s+", " ", clean_input).strip()

    # Try 1: Exact match
    lookup_key = f"{src_lang}|{tgt_lang}|{clean_input}"
    if lookup_key in HYBRID_DB:
        return HYBRID_DB[lookup_key], 100.0

    # Try 2: Without articles (a, an, the)
    clean_no_art = re.sub(r"\b(a|an|the)\b ", "", clean_input)
    clean_no_art = re.sub(r"\s+", " ", clean_no_art).strip()
    lookup_key_no_art = f"{src_lang}|{tgt_lang}|{clean_no_art}"
    if lookup_key_no_art in HYBRID_DB:
        return HYBRID_DB[lookup_key_no_art], 100.0

    # Try 3: Fuzzy greeting matching (Oromo only)
    if src_lang == "om":
        if clean_input.startswith("akkam") or "nagaa" in clean_input or "baga nagaan" in clean_input:
            if tgt_lang == "am":
                return "እንዴት ነው? / እንኳን ደህና መጡ።", 100.0
            elif tgt_lang == "en":
                return "How are you? / Welcome.", 100.0

    # Neural fallback
    reversed_words = list(reversed(sentence.split()))
    src_text = f"<2{tgt_lang}> " + " ".join(reversed_words)
    src_tensor = torch.tensor(vocab.encode(src_text)).unsqueeze(0).to(device)

    banned_ids = []
    if tgt_lang == "am":
        for wid, w in vocab.id2word.items():
            if re.search(r"[a-zA-Z]", w):
                banned_ids.append(wid)
    elif tgt_lang in ("en", "om"):
        for wid, w in vocab.id2word.items():
            if re.search(r"[\u1200-\u137F]", w):
                banned_ids.append(wid)

    with torch.no_grad():
        encoder_outputs, hidden = model.encoder(src_tensor)
        hidden = hidden.unsqueeze(0).repeat(2, 1, 1)
        cell = torch.zeros_like(hidden).to(device)

        trg_indexes = [vocab.word2id["<sos>"]]
        probs = []
        for i in range(20):
            trg_tensor = torch.tensor([trg_indexes[-1]]).to(device)
            output, hidden, cell = model.decoder(trg_tensor, hidden, cell, encoder_outputs)

            for prev_word in set(trg_indexes):
                output[0, prev_word] -= 5.0
            for banned_id in banned_ids:
                output[0, banned_id] = -99999.0

            prob_dist = F.softmax(output, dim=1)
            pred_token = output.argmax(1).item()
            probs.append(prob_dist[0, pred_token].item())
            trg_indexes.append(pred_token)

            if pred_token == vocab.word2id["<eos>"] and i > 3:
                break

    words = []
    for i in trg_indexes[1:]:
        if i == vocab.word2id["<eos>"]: break
        if i in (vocab.word2id["<sos>"], vocab.word2id["<pad>"]): continue
        word = vocab.id2word.get(i, "")
        if word in ("<2am>", "<2om>", "<2en>", "<unk>"): continue
        words.append(word)

    confidence = (sum(probs) / len(probs) * 100) if probs else 0.0
    result = " ".join(words)
    result = re.sub(r"\s+([,.!?])", r"\1", result)

    if re.search(r"([^a-zA-Z0-9\s])\1{2,}", result):
        return "[Model is still training: Please try again later]", confidence

    stop_words = ["and", "the", "a", "of", "to", "in", "is", "that"]
    is_garbage = len(words) < 5 and all(w.lower() in stop_words or w in [",", "."] for w in words)
    if is_garbage:
        return "[Model is still training: Please try again later]", confidence

    return result, confidence

# ============================================================
# 6. CUSTOM 3-DOTS MENU
# ============================================================
def render_menu():
    menu_ctx = st.popover("⋮ Menu") if hasattr(st, "popover") else st.expander("⋮ Menu")

    with menu_ctx:
        tabs = st.tabs(["ℹ️ About", "🛠️ Recent Work", "📊 Stats", "🔗 Links", "❓ Help"])

        # ---------- ABOUT ----------
        with tabs[0]:
            st.markdown("""
            ### 🌳 Saiko — Trilingual Machine Translation

            **Afaan Oromoo ↔ Amharic ↔ English** — 6 translation directions with **one model**.

            - **Built from scratch** — 100% custom PyTorch, no pre-trained weights, no pre-trained tokenizer
            - **Neural engine:** 2-layer Bi-LSTM encoder (256+256=512) · Bahdanau attention · 2-layer Uni-LSTM decoder (256) · output 50,004 classes
            - **Parameters:** 81,391,188
            - **Hybrid dictionary:** 42,739 canonical entries (6 directions)
            - **Behaviour:**
              - Dictionary hit → instant **100.0%** confidence
              - Unseen sentence → neural fallback, honest ~16–32% confidence

            **Author:** Lema Wagari — Jimma University ECE · AI Intern at EAII
            """)

        # ---------- RECENT WORK ----------
        with tabs[1]:
            st.markdown("""
            ### 🛠️ Recent Work & Updates

            - ✅ **Canonical dictionary rebuilt** — 42,924 → **42,739** entries (punctuation + whitespace normalized, 164 duplicates merged)
            - ✅ **Dictionary robustness = 200/200 (100%)** under case + punctuation perturbation
            - ✅ **Meeting / presentation phrases added** — *Welcome to our meeting*, *Go from here*, *Let's start the meeting*, *Any questions?*, etc.
            - ✅ **Dialogue Q&A set added** — school, age, name, origin, work, family, invitations, confirmations
            - ✅ **Target routing tag alignment fixed** in evaluation — `<sos> <2xx> … <eos>` for test targets
            - ✅ **Script-banning mask** — Latin banned in Amharic target · Ethiopic banned in En/Oromo targets
            - ✅ **Architecture diagram corrected** — 50,004 vocab, Batch 64, LR 1e-4, Embedding 256, `<2xx>` tags, Sutskever reversal
            - 🔄 **Training:** Epoch **7**, Batch **20,001**, Best loss **3.1130**, Teacher Forcing **20%**
            - ✅ **Evaluation:** held-out BLEU **0.00–3.88**, seen BLEU **0.51–36.37**, chrF++ **5.39–29.64**, confidence calibrated to BLEU
            """)

        # ---------- STATS ----------
        with tabs[2]:
            st.markdown("""
            ### 📊 Model & Data Stats

            | Item | Value |
            |---|---|
            | Trainable parameters | **81,391,188** |
            | Vocabulary | **50,004** word-level tokens |
            | Special IDs | `<pad>=0`, `<sos>=1`, `<eos>=2`, `<unk>=3`, `<2om>=4`, `<2am>=5`, `<2en>=6` |
            | Dataset | **1,652,398** aligned pairs |
            | Routing tags | `<2en>` 824,169 · `<2am>` 671,124 · `<2om>` 157,105 |
            | Dictionary | **42,739** canonical entries (3.61 MB) |
            | Directions | 6 (om↔am, om↔en, am↔en) |
            | Checkpoints | light 326 MB · heavy 977 MB |
            | Architecture | 2-layer Bi-LSTM + Bahdanau + 2-layer Uni-LSTM |
            | Training | Adam 1e-4 · Batch 64 · Dropout 0.1 · Grad clip 1.0 · TF 35→20% |
            """)

        # ---------- LINKS ----------
        with tabs[3]:
            st.markdown("""
            ### 🔗 Links

            - 🌐 **Live App:** https://saikoai.streamlit.app/
            - 💻 **GitHub Code:** https://github.com/lamawagari40-blip/oromo-translator
            - 🤖 **Hugging Face Model:** https://huggingface.co/lwagari/saiko-lstm-model
            - 📊 **Hugging Face Dataset:** https://huggingface.co/datasets/lwagari/saiko-data
            - 🌍 **Portfolio:** https://lamawagari40-blip.github.io/lema-portfolio/
            - 👔 **LinkedIn:** https://www.linkedin.com/in/lemma-wagari-8566543b2
            """)

        # ---------- HELP ----------
        with tabs[4]:
            st.markdown("""
            ### ❓ How to Use

            1. Choose **From** and **To** languages (6 directions available)
            2. Type your sentence in **Input text**
            3. Click **Translate 🚀**
            4. Read result + confidence:
               - **100.0%** → dictionary hit (guaranteed)
               - **~16–32%** → neural fallback (model still training; honest uncertainty)
            5. Use **⇄ Swap Languages** or **🗑 Clear** for quick reset

            **Tips**
            - Common greetings, dialogue, and meeting phrases → dictionary
            - New/unseen sentences → neural model
            - If output says *"Model is still training"* → neural fallback returned low-quality output and was rejected
            """)

# ============================================================
# 7. SESSION STATE DEFAULTS
# ============================================================
LANGS = ["om", "am", "en"]
LANG_NAME = {"om": "Afaan Oromoo", "am": "አማርኛ", "en": "English"}

if "src" not in st.session_state: st.session_state["src"] = "om"
if "tgt" not in st.session_state: st.session_state["tgt"] = "en"
if "input_text" not in st.session_state: st.session_state["input_text"] = ""

def set_example(text, src=None, tgt=None):
    st.session_state["input_text"] = text
    if src: st.session_state["src"] = src
    if tgt: st.session_state["tgt"] = tgt

def swap_langs():
    st.session_state["src"], st.session_state["tgt"] = st.session_state["tgt"], st.session_state["src"]

def clear_input():
    st.session_state["input_text"] = ""

# ============================================================
# 8. TOP BAR — TITLE + MENU
# ============================================================
top_l, top_r = st.columns([0.82, 0.18])
with top_r:
    render_menu()

st.markdown('<h1 class="title-text">🌳 Saiko</h1>', unsafe_allow_html=True)
st.markdown('<p class="welcome-text">Baga Nagaan Dhuftan!</p>', unsafe_allow_html=True)
st.markdown('<p class="subtitle-text">Trilingual Machine Translation</p>', unsafe_allow_html=True)

# ============================================================
# 9. LOAD MODEL
# ============================================================
try:
    model, vocab = load_model()
except Exception as e:
    st.error(f"Model loading failed. Error: {e}")
    model, vocab = None, None

# ============================================================
# 10. MAIN TRANSLATION UI
# ============================================================
col1, col2 = st.columns(2)
with col1:
    src = st.selectbox("From", LANGS, format_func=lambda x: LANG_NAME[x], key="src")
with col2:
    tgt = st.selectbox("To", LANGS, format_func=lambda x: LANG_NAME[x], key="tgt")

# action buttons
b1, b2, b3 = st.columns([0.4, 0.3, 0.3])
with b1:
    st.button("⇄ Swap Languages", on_click=swap_langs, use_container_width=True)
with b2:
    st.button("🗑 Clear", on_click=clear_input, use_container_width=True)
with b3:
    st.caption("Quick tools")

# quick examples
with st.expander("✨ Quick examples", expanded=False):
    e1, e2, e3 = st.columns(3)
    e1.button("Akkam (om→en)", on_click=set_example,
              args=("Akkam", "om", "en"), use_container_width=True)
    e2.button("Haadha koo nan jaaladha. (om→en)", on_click=set_example,
              args=("Haadha koo nan jaaladha.", "om", "en"), use_container_width=True)
    e3.button("Welcome to our meeting (en→am)", on_click=set_example,
              args=("Welcome to our meeting", "en", "am"), use_container_width=True)
    e4, e5, e6 = st.columns(3)
    e4.button("Go from here (en→om)", on_click=set_example,
              args=("Go from here", "en", "om"), use_container_width=True)
    e5.button("Kutaa meeqa barattaa? (om→en)", on_click=set_example,
              args=("Kutaa meeqa barattaa?", "om", "en"), use_container_width=True)
    e6.button("Ani mana nan deema (om→en)", on_click=set_example,
              args=("Ani mana nan deema", "om", "en"), use_container_width=True)

# text area
text = st.text_area("Input text", placeholder="Enter text to translate...",
                    height=150, key="input_text")

# translate action
if st.button("Translate 🚀"):
    if not text.strip():
        st.warning("Please enter some text to translate.")
    elif src == tgt:
        st.info("Source and target languages are the same.")
    elif model is None:
        st.error("Model failed to load. Please reboot the app.")
    else:
        with st.spinner("Saiko is translating..."):
            try:
                result, confidence = translate(model, vocab, text, src, tgt)
                st.success(result)
                st.caption(f"Confidence: {confidence:.1f}%")
                with st.expander("📋 Copy output"):
                    st.code(result, language=None)
            except Exception as e:
                st.error(f"Translation error: {e}")
