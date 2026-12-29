"""Build the custom word-level vocabulary from the dataset.

Reads the dataset pickle from Hugging Face:
    lwagari/saiko-data → lstm_trilingual_data.pkl

Writes:
    2_preprocess/metadata/vocabulary_stats.json
"""

import json
import pickle
from collections import Counter
from pathlib import Path

from huggingface_hub import hf_hub_download

from .vocabulary import Vocab
from .special_tokens import SPECIAL_TOKENS

META_DIR = Path("2_preprocess/metadata")
META_DIR.mkdir(parents=True, exist_ok=True)

HF_DATASET_REPO = "lwagari/saiko-data"
HF_DATASET_FILE = "lstm_trilingual_data.pkl"


def build_from_dataset():
    """Count tokens in the encoded training dataset and report stats."""
    path = hf_hub_download(HF_DATASET_REPO, HF_DATASET_FILE, repo_type="dataset")
    with open(path, "rb") as f:
        data = pickle.load(f)

    src = data["src"]
    tgt = data["tgt"]
    vocab = data["vocab"]

    id2word = vocab.id2word

    # ---- count tokens across the whole dataset ----
    counts = Counter()
    for seq in src:
        for idx in seq:
            counts[int(idx)] += 1
    for seq in tgt:
        for idx in seq:
            counts[int(idx)] += 1

    # ---- most frequent words (skip special IDs 0-6) ----
    top = []
    for idx, c in counts.most_common(30):
        if idx <= 6:
            continue
        top.append({"id": idx, "word": id2word.get(idx, "?"), "count": c})

    stats = {
        "pairs": len(src),
        "vocab_size": len(vocab.word2id),
        "special_tokens": SPECIAL_TOKENS,
        "total_tokens": sum(counts.values()),
        "unique_ids_used": len(counts),
        "top_30_content_tokens": top,
    }

    out = META_DIR / "vocabulary_stats.json"
    with open(out, "w", encoding="utf-8") as f:
        json.dump(stats, f, indent=2, ensure_ascii=False)

    print(f"vocab_size      : {stats['vocab_size']:,}")
    print(f"pairs           : {stats['pairs']:,}")
    print(f"total_tokens    : {stats['total_tokens']:,}")
    print(f"unique_ids_used : {stats['unique_ids_used']:,}")
    print(f"stats → {out}")
    return stats


if __name__ == "__main__":
    build_from_dataset()
