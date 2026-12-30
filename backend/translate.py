"""Translation pipeline — dictionary first, neural fallback second."""

import re
import torch
import torch.nn.functional as F

from backend.loaders import load_hybrid_dict, DEVICE

# Common English words to block when target is Afaan Oromoo (Latin script)
ENGLISH_BLOCKLIST = {
    "the", "and", "of", "to", "in", "is", "are", "was", "were", "be", "been",
    "a", "an", "for", "with", "from", "this", "that", "these", "those",
    "it", "he", "she", "they", "we", "you", "i", "his", "her", "their",
    "not", "no", "yes", "on", "at", "by", "or", "but", "as", "if", "then",
    "will", "can", "have", "has", "had", "do", "does", "did", "sacred",
    "realistic", "bible", "brothers", "foretold", "certain", "be", "to"
}


def translate(model, vocab, sentence, src_lang, tgt_lang):
    HYBRID_DB = load_hybrid_dict()

    # ---------- 1. Normalize input ----------
    clean_input = sentence.lower().strip()
    clean_input = re.sub(r"[^\w\s]", "", clean_input)
    clean_input = re.sub(r"\s+", " ", clean_input).strip()

    # ---------- 2. Dictionary Try 1 — exact match ----------
    lookup_key = f"{src_lang}|{tgt_lang}|{clean_input}"
    if lookup_key in HYBRID_DB:
        return HYBRID_DB[lookup_key], 100.0

    # ---------- 3. Dictionary Try 2 — article-stripped ----------
    clean_no_art = re.sub(r"\b(a|an|the)\b ", "", clean_input)
    clean_no_art = re.sub(r"\s+", " ", clean_no_art).strip()
    lookup_key_no_art = f"{src_lang}|{tgt_lang}|{clean_no_art}"
    if lookup_key_no_art in HYBRID_DB:
        return HYBRID_DB[lookup_key_no_art], 100.0

    # ---------- 4. Dictionary Try 3 — fuzzy greeting (Oromo only) ----------
    if src_lang == "om":
        if (clean_input.startswith("akkam")
                or "nagaa" in clean_input
                or "baga nagaan" in clean_input):
            if tgt_lang == "am":
                return "እንዴት ነው? / እንኳን ደህና መጡ።", 100.0
            elif tgt_lang == "en":
                return "How are you? / Welcome.", 100.0

    # ---------- 5. Neural fallback ----------
    if hasattr(model, "eval"):
        model.eval()

    reversed_words = list(reversed(clean_input.split()))
    src_text = f"<2{tgt_lang}> " + " ".join(reversed_words)
    src_tensor = torch.tensor(vocab.encode(src_text)).unsqueeze(0).to(DEVICE)

    pad_id = vocab.word2id.get("<pad>", 0)
    sos_id = vocab.word2id.get("<sos>", 1)
    eos_id = vocab.word2id.get("<eos>", 2)
    unk_id = vocab.word2id.get("<unk>", 3)

    special_ids = {
        pad_id, sos_id, eos_id, unk_id,
        vocab.word2id.get("<2om>", 4),
        vocab.word2id.get("<2am>", 5),
        vocab.word2id.get("<2en>", 6),
    }

    # Ban <unk> + wrong script (+ English words when target is Oromo)
    banned_ids = [unk_id]
    for wid, w in vocab.id2word.items():
        if wid in special_ids:
            continue
        w_str = str(w)
        if w_str.startswith("<") and w_str.endswith(">"):
            continue

        if tgt_lang == "am":
            if re.search(r"[a-zA-Z]", w_str):
                banned_ids.append(wid)
        elif tgt_lang == "en":
            if re.search(r"[\u1200-\u137F]", w_str):
                banned_ids.append(wid)
        elif tgt_lang == "om":
            if re.search(r"[\u1200-\u137F]", w_str):
                banned_ids.append(wid)
            if w_str.lower() in ENGLISH_BLOCKLIST:
                banned_ids.append(wid)

    with torch.no_grad():
        encoder_outputs, hidden = model.encoder(src_tensor)
        hidden = hidden.unsqueeze(0).repeat(2, 1, 1)
        cell = torch.zeros_like(hidden).to(DEVICE)

        trg_indexes = [sos_id]
        probs = []
        seen_bigrams = set()

        for i in range(20):
            trg_tensor = torch.tensor([trg_indexes[-1]]).to(DEVICE)
            output, hidden, cell = model.decoder(
                trg_tensor, hidden, cell, encoder_outputs
            )

            for prev_word in set(trg_indexes):
                if prev_word not in special_ids:
                    output[0, prev_word] -= 0.5

            if trg_indexes:
                last_tok = trg_indexes[-1]
                for (a, b) in seen_bigrams:
                    if a == last_tok:
                        output[0, b] = -99999.0

            for banned_id in banned_ids:
                output[0, banned_id] = -99999.0

            prob_dist = F.softmax(output, dim=1)
            pred_token = output.argmax(1).item()
            probs.append(prob_dist[0, pred_token].item())

            if trg_indexes:
                seen_bigrams.add((trg_indexes[-1], pred_token))
            trg_indexes.append(pred_token)

            if pred_token == eos_id and i > 3:
                break

    # ---------- 6. Detokenize ----------
    words = []
    for i in trg_indexes[1:]:
        if i == eos_id:
            break
        if i in (sos_id, pad_id):
            continue
        word = vocab.id2word.get(i, "")
        if word in ("<2am>", "<2om>", "<2en>", "<unk>"):
            continue
        words.append(word)

    confidence = (sum(probs) / len(probs) * 100) if probs else 0.0
    result = " ".join(words)
    result = re.sub(r"\s+([,.!?])", r"\1", result)

    # ---------- 7. Garbage guards ----------
    if not result.strip():
        return "[Model is still training: Please try again later]", confidence

    if re.search(r"([^a-zA-Z0-9\s])\1{2,}", result):
        return "[Model is still training: Please try again later]", confidence

    return result, confidence
