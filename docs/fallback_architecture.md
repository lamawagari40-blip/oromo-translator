# Fallback Architecture — Verifiable & Reproducible Translation Pipeline

Saiko treats neural fallback as a **measurable engineering feature**, not just a UI label.

## Pipeline Decision Flow

```text
Translation Request (text, src_lang, tgt_lang)
   ↓
1. Input Validation & Normalization
   - lowercase, strip punctuation, collapse spaces
   - validate language in {om, am, en}
   ↓
2. Dictionary Retrieval Engine
   - dictionary_exact   (exact key hit → 100.0%)
   - dictionary_phrase  (article-stripped / fuzzy greeting → 100.0%)
   - dictionary_partial (phrase/word coverage ≥ 50% of content words + target script valid → ≤ 65.0%)
   ↓ (if no valid dictionary match)
3. Neural Fallback — Custom PyTorch NMT Model
   - 2-layer Bi-LSTM Encoder + Bahdanau Attention + 2-layer LSTM Decoder
   - 81,391,188 parameters, 50,004 word-level vocabulary
   - decoding guards: <unk> banned, wrong-script mask, English blocklist for Oromo,
     repetition penalty -0.5, bigram blocking
   ↓
4. Output Validation & Quality Assessment (QualityAgent)
   - empty output check
   - target script validity
   - confidence threshold ≥ 50.0%
   - length ratio 0.3 – 3.0
   ↓
5. Translation Response + Execution Metadata
   - text, confidence, source, ok, reason, src, tgt
   - meta: direction, engine, dictionary_match, model_invoked, inference_ms
