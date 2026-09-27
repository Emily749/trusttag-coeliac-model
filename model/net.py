"""
A from-scratch neural net for the SAFE/CAUTION/UNSAFE ingredients
classifier — random-initialised embeddings, no pretrained weights of any
kind. Architecture: embedding -> bidirectional LSTM -> additive attention
pooling -> linear classifier.

The attention layer isn't just there for accuracy — it gives us a
per-token weight, so at inference time we can report which ingredient
tokens the model actually attended to most, as a (real, model-derived)
stand-in for the "reasoning" the mocked version faked with if/else rules.
"""

import torch
import torch.nn as nn

PAD_IDX = 0


class GlutenAttentionClassifier(nn.Module):
    def __init__(
        self,
        vocab_size: int,
        embed_dim: int = 96,
        hidden_dim: int = 96,
        num_classes: int = 3,
        dropout: float = 0.3,
    ):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, embed_dim, padding_idx=PAD_IDX)
        self.lstm = nn.LSTM(
            embed_dim, hidden_dim, batch_first=True, bidirectional=True
        )
        lstm_out_dim = hidden_dim * 2
        self.attn = nn.Linear(lstm_out_dim, 1)
        self.dropout = nn.Dropout(dropout)
        self.classifier = nn.Linear(lstm_out_dim, num_classes)

    def forward(self, token_ids: torch.Tensor):
        # token_ids: (batch, seq_len)
        mask = (token_ids != PAD_IDX).float()  # (batch, seq_len)

        embedded = self.embedding(token_ids)  # (batch, seq_len, embed_dim)
        lstm_out, _ = self.lstm(embedded)  # (batch, seq_len, hidden*2)

        attn_scores = self.attn(lstm_out).squeeze(-1)  # (batch, seq_len)
        attn_scores = attn_scores.masked_fill(mask == 0, float("-inf"))
        attn_weights = torch.softmax(attn_scores, dim=-1)  # (batch, seq_len)

        pooled = torch.bmm(attn_weights.unsqueeze(1), lstm_out).squeeze(1)  # (batch, hidden*2)
        pooled = self.dropout(pooled)
        logits = self.classifier(pooled)  # (batch, num_classes)
        return logits, attn_weights
