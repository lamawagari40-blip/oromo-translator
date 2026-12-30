# Vocabulary

Saiko uses a custom word-level vocabulary of **50,004 tokens**.

## Construction

- Built from the cleaned trilingual corpus
- Minimum frequency filtering
- Special tokens registered first (IDs 0–6)
- Remaining word IDs assigned by frequency

## Structure

```python
class Vocab:
    word2id: dict[str, int]
    id2word: dict[int, str]
