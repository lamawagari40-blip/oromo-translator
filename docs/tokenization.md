# Tokenization

Saiko currently uses a **word-level tokenizer** built completely from scratch (no external tokenizer libraries).

## Vocabulary Size

- **50,004** word-level tokens
- Built during training from the cleaned trilingual corpus
- Stored in `vocab_trilingual.pkl` on Hugging Face

## Special Tokens & Routing Tags

All special IDs must match training (`<pad>=0` through `<2en>=6`):

| Token | ID | Purpose |
|---|---|---|
| `<pad>` | 0 | Padding (ignored by CrossEntropyLoss via `ignore_index=0`) |
| `<sos>` | 1 | Start of sequence (decoder initial input) |
| `<eos>` | 2 | End of sequence (stop signal) |
| `<unk>` | 3 | Unknown / out-of-vocabulary word |
| `<2om>` | 4 | Routing tag → Afaan Oromoo |
| `<2am>` | 5 | Routing tag → Amharic |
| `<2en>` | 6 | Routing tag → English |

## Encoding Format (Training & Inference)

1. **Target tag** `<2xx>` is placed at the beginning of the source sequence.
2. **Source words are reversed** before encoding.
3. `vocab.encode(text)` wraps the sequence with `<sos>` at the start and `<eos>` at the end.

Example:
```python
text = "<2en> deema nan mana ani"
ids = vocab.encode(text)
# -> [1, 6, 24046, 227, 503, 2164, 2]
# -> ['<sos>', '<2en>', 'deema', 'nan', 'mana', 'ani', '<eos>']
