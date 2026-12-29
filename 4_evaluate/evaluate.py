"""Held-out evaluation — BLEU / chrF++ / TER / confidence / error analysis.

Loads the trained model + vocab + dictionary from Hugging Face,
translates curated held-out items per direction, and prints a summary table.
"""

import json
import re
from pathlib import Path

import torch
from huggingface_hub import hf_hub_download

from backend.model import Vocab, Encoder, Attention, Decoder, Seq2Seq
from backend.config import (
    HF_MODEL_REPO, MODEL_FILE, VOCAB_FILE, DICT_FILE,
    EMB_DIM, HID_DIM, DROPOUT,
)
from backend.translate import translate

from .metrics import summarize
from .confidence import mean_confidence
from .error_analysis import analyze

DEVICE = torch.device("cpu")
DIRECTIONS = ["om|en", "en|om", "am|en", "en|am", "om|am", "am|om"]


def load_model_and_vocab():
    vocab_path = hf_hub_download(HF_MODEL_REPO, VOCAB_FILE)
    model_path = hf_hub_download(HF_MODEL_REPO, MODEL_FILE)
    import pickle
    with open(vocab_path, "rb") as f:
        vocab = pickle.load(f)
    I = O = len(vocab.word2id)
    attn = Attention(HID_DIM, HID_DIM)
    enc = Encoder(I, EMB_DIM, HID_DIM, HID_DIM, DROPOUT)
    dec = Decoder(O, EMB_DIM, HID_DIM, HID_DIM, DROPOUT, attn)
    model = Seq2Seq(enc, dec, DEVICE).to(DEVICE)
    model.load_state_dict(torch.load(model_path, map_location=DEVICE))
    model.eval()
    return model, vocab


def evaluate_heldout(samples_by_dir, model, vocab):
    """samples_by_dir: { 'om|en': [(src, ref), ...], ... }"""
    results = {}
    all_examples = []

    for d in DIRECTIONS:
        items = samples_by_dir.get(d, [])
        if not items:
            continue
        sl, tl = d.split("|")
        hyps, refs, confs = [], [], []
        for src, ref in items:
            pred, conf = translate(model, vocab, src, sl, tl)
            hyps.append(pred)
            refs.append(ref)
            confs.append(conf)
            all_examples.append({"src": src, "ref": ref, "hyp": pred, "tgt_lang": tl})
        results[d] = summarize(hyps, refs)
        results[d]["mean_conf"] = mean_confidence(confs)

    counter, samples = analyze(all_examples)
    return results, counter, samples


def run():
    print("Loading model + vocab ...")
    model, vocab = load_model_and_vocab()

    # TODO: replace with your curated held-out list
    # Format: {"om|en": [("Boru ...", "Tomorrow ..."), ...]}
    heldout = {}
    if Path("heldout.json").exists():
        heldout = json.loads(Path("heldout.json").read_text(encoding="utf-8"))

    results, errors, samples = evaluate_heldout(heldout, model, vocab)

    print("\n=== Per-direction results ===")
    for d, r in results.items():
        print(f"{d:6} | n={r['n']:2} | BLEU {r['bleu']:5.2f} {r['bleu_ci']} | "
              f"chrF++ {r['chrfpp']:5.2f} | TER {r['ter']:6.1f} | "
              f"exact {r['exact_pct']:4.1f}% | conf {r['mean_conf']:4.1f}%")

    print("\n=== Error categories ===")
    print(dict(errors))


if __name__ == "__main__":
    run()
