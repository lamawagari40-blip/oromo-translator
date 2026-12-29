"""Neural fallback inference — reverse + tag -> encode -> decode."""

import re
import torch
import torch.nn.functional as F

from backend.loaders import load_model, DEVICE
from .postprocess import detokenize, fix_spacing, is_garbage, mean_confidence


def neural_translate(sentence, src_lang, tgt_lang, model=None, vocab=None, max_len=20):
    """Run the neural model for one sentence.

    Returns:
        (text, confidence)
    """
    if model is None or vocab is None:
        model, vocab = load_model()

    # source preparation
    reversed_words = list(reversed(sentence.split()))
    src_text = f"<2{tgt_lang}> " + " ".join(reversed_words)
    src_tensor = torch.tensor(vocab.encode(src_text)).unsqueeze(0).to(DEVICE)

    # script-banning mask
    banned = []
    if tgt_lang == "am":
        banned = [w for w, t in vocab.id2word.items() if re.search(r"[a-zA-Z]", t)]
    else:
        banned = [w for w, t in vocab.id2word.items() if re.search(r"[\u1200-\u137F]", t)]

    with torch.no_grad():
        eo, h = model.encoder(src_tensor)
        h = h.unsqueeze(0).repeat(2, 1, 1)
        c = torch.zeros_like(h).to(DEVICE)

        idxs = [vocab.word2id["<sos>"]]
        probs = []
        for i in range(max_len):
            t = torch.tensor([idxs[-1]]).to(DEVICE)
            out, h, c = model.decoder(t, h, c, eo)

            for pw in set(idxs):
                out[0, pw] -= 5.0
            for b in banned:
                out[0, b] = -99999.0

            p = F.softmax(out, dim=1)
            tok = out.argmax(1).item()
            probs.append(p[0, tok].item())
            idxs.append(tok)

            if tok == vocab.word2id["<eos>"] and i > 3:
                break

    words = detokenize(idxs[1:], vocab.id2word)
    conf = mean_confidence(probs)
    result = fix_spacing(" ".join(words))

    if is_garbage(words):
        return "[Model is still training: Please try again later]", conf

    return result, conf
