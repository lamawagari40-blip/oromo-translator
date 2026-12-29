"""Dictionary lookup — canonical 42,739-entry hybrid dictionary."""

import json
import re
from functools import lru_cache
from huggingface_hub import hf_hub_download

from backend.config import HF_MODEL_REPO, DICT_FILE

FALLBACK_GREETINGS = {
    "om": {
        "am": "እንዴት ነው? / እንኳን ደህና መጡ።",
        "en": "How are you? / Welcome.",
    }
}


def normalize(text):
    t = str(text).lower().strip()
    t = re.sub(r"[^\w\s]", "", t)
    return re.sub(r"\s+", " ", t).strip()


@lru_cache(maxsize=1)
def load_dictionary():
    try:
        path = hf_hub_download(HF_MODEL_REPO, DICT_FILE)
        with open(path, "r", encoding="utf-8") as f:
            return json.load(f)
    except Exception:
        return {}


def lookup(text, src, tgt):
    """Return (translation, confidence) if dictionary hits, else (None, 0.0)."""
    db = load_dictionary()
    ci = normalize(text)

    # Try 1 — exact
    k = f"{src}|{tgt}|{ci}"
    if k in db:
        return db[k], 100.0

    # Try 2 — article-stripped
    no_art = re.sub(r"\b(a|an|the)\b ", "", ci)
    no_art = re.sub(r"\s+", " ", no_art).strip()
    k2 = f"{src}|{tgt}|{no_art}"
    if k2 in db:
        return db[k2], 100.0

    # Try 3 — fuzzy Oromo greeting
    if src == "om" and (ci.startswith("akkam") or "nagaa" in ci or "baga nagaan" in ci):
        return FALLBACK_GREETINGS["om"].get(tgt), 100.0

    return None, 0.0
