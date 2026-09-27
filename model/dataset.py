import torch
from torch.utils.data import Dataset

from model.vocab import Vocab

LABELS = ["SAFE", "CAUTION", "UNSAFE"]
LABEL_TO_ID = {label: i for i, label in enumerate(LABELS)}


class IngredientDataset(Dataset):
    def __init__(self, texts: list[str], labels: list[str], vocab: Vocab, max_len: int = 64):
        self.texts = texts
        self.labels = labels
        self.vocab = vocab
        self.max_len = max_len

    def __len__(self) -> int:
        return len(self.texts)

    def __getitem__(self, idx: int):
        ids = self.vocab.encode(self.texts[idx], self.max_len)
        label_id = LABEL_TO_ID[self.labels[idx]]
        return torch.tensor(ids, dtype=torch.long), torch.tensor(label_id, dtype=torch.long)
