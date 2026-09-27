"""A small from-scratch vocabulary — no pretrained embeddings or tokenizer."""

import json
from collections import Counter
from pathlib import Path

PAD, UNK = "<pad>", "<unk>"


def tokenize(text: str) -> list[str]:
    # Ingredients text is already lowercased/cleaned by build_dataset.py.
    # Split on whitespace and commas so "wheat flour, sugar" -> separate
    # ingredient tokens rather than one long comma-joined string.
    return [t for t in text.replace(",", " , ").split(" ") if t]


class Vocab:
    def __init__(self, token_to_id: dict[str, int]):
        self.token_to_id = token_to_id
        self.id_to_token = {i: t for t, i in token_to_id.items()}

    @classmethod
    def build(cls, texts: list[str], min_freq: int = 2, max_size: int = 20000) -> "Vocab":
        counts = Counter()
        for text in texts:
            counts.update(tokenize(text))

        token_to_id = {PAD: 0, UNK: 1}
        for token, freq in counts.most_common(max_size):
            if freq < min_freq:
                continue
            if token not in token_to_id:
                token_to_id[token] = len(token_to_id)
        return cls(token_to_id)

    def encode(self, text: str, max_len: int) -> list[int]:
        ids = [self.token_to_id.get(tok, self.token_to_id[UNK]) for tok in tokenize(text)]
        ids = ids[:max_len]
        ids += [self.token_to_id[PAD]] * (max_len - len(ids))
        return ids

    def token_at(self, idx: int) -> str:
        return self.id_to_token.get(idx, UNK)

    def __len__(self) -> int:
        return len(self.token_to_id)

    def save(self, path: str | Path) -> None:
        Path(path).write_text(json.dumps(self.token_to_id))

    @classmethod
    def load(cls, path: str | Path) -> "Vocab":
        return cls(json.loads(Path(path).read_text()))
