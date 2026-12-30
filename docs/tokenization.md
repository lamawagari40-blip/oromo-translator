# Tokenization

Saiko uses a **word-level tokenizer** built from scratch.

## Special Tokens

| Token | ID | Purpose |
|---|---|---|
| `<pad>` | 0 | padding |
| `<sos>` | 1 | start of sequence |
| `<eos>` | 2 | end of sequence |
| `<unk>` | 3 | unknown word |
| `<2om>` | 4 | route to Afaan Oromoo |
| `<2am>` | 5 | route to Amharic |
| `<2en>` | 6 | route to English |

## Encoding

```python
ids = vocab.encode("<2en> akkam nagumaa")
# [1, <2en_id>, ..., <eos_id>]
