"""Loaders — download model, vocab and hybrid dictionary from Hugging Face.

Includes a custom unpickler so vocab_trilingual.pkl (pickled during training
with Vocab in __main__) loads correctly after the frontend/backend split.
"""

import json
import pickle
import torch
import streamlit as st
from huggingface_hub import hf_hub_download

from backend.config import (
    HF_MODEL_REPO,
    MODEL_FILE,
    VOCAB_FILE,
    DICT_FILE,
    INPUT_DIM,
    OUTPUT_DIM,
    EMB_DIM,
    HID_DIM,
    N_LAYERS,
    DROPOUT,
)
from backend.model import Vocab, Encoder, Attention, Decoder, Seq2Seq

DEVICE = torch.device("cpu")


class _VocabUnpickler(pickle.Unpickler):
    """Redirect __main__.Vocab → backend.model.Vocab during unpickling."""
    def find_class(self, module, name):
        if module == "__main__" and name == "Vocab":
            return Vocab
        return super().find_class(module, name)


@st.cache_resource(show_spinner="Loading Saiko AI from Hugging Face...")
def load_model():
    """Download vocab + weights, build the Seq2Seq, load state, eval mode."""
    vocab_path = hf_hub_download(repo_id=HF_MODEL_REPO, filename=VOCAB_FILE)
    model_path = hf_hub_download(repo_id=HF_MODEL_REPO, filename=MODEL_FILE)

    with open(vocab_path, "rb") as f:
        vocab = _VocabUnpickler(f).load()

    I = O = len(vocab.word2id)          # 50,004
    attn = Attention(HID_DIM, HID_DIM)
    enc = Encoder(I, EMB_DIM, HID_DIM, HID_DIM, DROPOUT)
    dec = Decoder(O, EMB_DIM, HID_DIM, HID_DIM, DROPOUT, attn)
    model = Seq2Seq(enc, dec, DEVICE).to(DEVICE)

    model.load_state_dict(torch.load(model_path, map_location=DEVICE))
    model.eval()
    return model, vocab


@st.cache_resource(show_spinner="Loading Dictionary (42,739 entries)...")
def load_hybrid_dict():
    """Download the canonical hybrid dictionary JSON (6 directions)."""
    try:
        dict_path = hf_hub_download(repo_id=HF_MODEL_REPO, filename=DICT_FILE)
        with open(dict_path, "r", encoding="utf-8") as f:
            return json.load(f)
    except Exception:
        return {}
