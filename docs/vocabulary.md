# Vocabulary

Saiko uses a custom **word-level vocabulary** of **50,004 tokens**, built from scratch during training.

## Construction

- Built from the cleaned trilingual corpus (`1,505,233` aligned pairs)
- Minimum frequency filtering during corpus preparation
- Special tokens and routing tags registered first (IDs `0–6`)
- Remaining word IDs assigned by frequency

## Structure

The `Vocab` class in `backend/model.py` (mirrored in `2_preprocess/tokenization/vocabulary.py`) contains:

```python
class Vocab:
    word2id: dict[str, int]   # token -> integer ID
    id2word: dict[int, str]   # integer ID -> token

    def encode(self, text: str) -> list[int]: ...
    def decode(self, ids: list[int]) -> list[str]: ...
    def __len__(self) -> int: ...
