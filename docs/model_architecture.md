# Model Architecture

Saiko's translation model is a custom PyTorch Seq2Seq network built from scratch.

## Encoder

- 2-layer Bidirectional LSTM
- Hidden size: 512
- Embeds source tokens into dense vectors

## Attention

- Bahdanau additive attention
- Aligns decoder steps with encoder states

## Decoder

- 2-layer Unidirectional LSTM
- Hidden size: 256
- Predicts target tokens one step at a time

## Parameters

- Total: ~81.5M
- Vocabulary: 50,004
- Embedding dimension: 256
- Dropout: 0.1

## Files

- `backend/model.py`
- `backend/tokenization/` (planned)
- `backend/model/` (planned package split)
