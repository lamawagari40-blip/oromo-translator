# Model Architecture

Saiko's neural translation model is a custom **PyTorch Sequence-to-Sequence (Seq2Seq)** network built from scratch with no pre-trained weights.

## Core Components

| Component | Class | Details |
|---|---|---|
| Vocabulary | `Vocab` | 50,004 word-level tokens (`<pad>=0` … `<2en>=6`) |
| Encoder | `Encoder` | 2-layer Bidirectional LSTM (`emb_dim=256`, `enc_hid_dim=256` → 512 bidirectional) + linear bridge (`512 → 256` with `tanh`) |
| Attention | `Attention` | Bahdanau additive attention over encoder outputs |
| Decoder | `Decoder` | 2-layer Unidirectional LSTM (`input=512+256=768`, `dec_hid_dim=256`) + `fc_out` projection to 50,004 vocab |
| Wrapper | `Seq2Seq` | Combines encoder + decoder and implements teacher-forced `forward(src, trg, teacher_forcing_ratio)` |

## Data Flow (Inference & Training)

1. **Source input** is tagged with the target routing token (`<2en>`, `<2am>`, `<2om>`) and reversed words, then encoded with `<sos>` … `<eos>`.
2. **Encoder** runs the 2-layer Bi-LSTM and concatenates the final forward + backward hidden states (`hidden[-2]`, `hidden[-1]`), passing them through `fc` + `tanh` to get a `[batch, 256]` context vector.
3. **Decoder initialization** repeats that hidden state to match the decoder's 2 layers (`hidden.unsqueeze(0).repeat(2, 1, 1)`), with zero initial cell state.
4. **Bahdanau Attention** computes softmax weights over all source positions at each decoding step and multiplies them with encoder outputs (`weighted`).
5. **Decoder LSTM** receives `[weighted; embedded_input]` at each step and predicts the next target token via `fc_out`.

## Parameter Breakdown (81,391,188 total)

| Module | Parameters | Share |
|---|---:|---:|
| `encoder.embedding` | 12,801,024 | 15.7% |
| `encoder.rnn` (Bi-LSTM) | 2,629,632 | 3.2% |
| `encoder.fc` | 131,328 | 0.2% |
| `attention` | 197,120 | 0.2% |
| `decoder.embedding` | 12,801,024 | 15.7% |
| `decoder.rnn` (Uni-LSTM) | 1,576,960 | 1.9% |
| `decoder.fc_out` | 51,254,100 | 63.0% |
| **Total** | **81,391,188** | **100%** |

## Training vs. Inference Consistency

- `Seq2Seq.forward()` implements teacher forcing (`teacher_forcing_ratio`) for training and feeds `<sos>` as the first decoder input.
- `backend/translate.py` performs autoregressive decoding from `<sos>`, stops on `<eos>`, and applies guards:
  - `<unk>` banned
  - wrong-script tokens banned (Latin vs Ethiopic)
  - common English words blocked when target is `om`
  - repetition penalty `-0.5`
  - repeated bigram blocking
- `model.eval()` is enabled in both `backend/loaders.py` and `backend/translate.py` to disable dropout during inference.

## Source Files

- Live implementation: `backend/model.py`
- Training entrypoint: `3_train/train_pivot.py` / `3_train/trainer.py`
- Tokenization mirror: `2_preprocess/tokenization/` (`special_tokens.py`, `vocabulary.py`, `tokenizer.py`)
