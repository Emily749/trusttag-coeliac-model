"""Shared inference logic used by both predict.py (CLI) and serve.py (API)."""

import json
from pathlib import Path

import torch

from model.dataset import LABELS
from model.net import GlutenAttentionClassifier
from model.vocab import PAD, Vocab, tokenize

ARTIFACT_DIR = Path("model/artifacts")


class GlutenModel:
    def __init__(self, artifact_dir: Path = ARTIFACT_DIR):
        checkpoint = torch.load(artifact_dir / "model.pt", map_location="cpu", weights_only=True)
        self.vocab = Vocab.load(artifact_dir / "vocab.json")
        self.max_len = checkpoint["max_len"]

        self.model = GlutenAttentionClassifier(
            vocab_size=checkpoint["vocab_size"],
            embed_dim=checkpoint["embed_dim"],
            hidden_dim=checkpoint["hidden_dim"],
        )
        self.model.load_state_dict(checkpoint["model_state"])
        self.model.eval()

    def predict(self, ingredients: str, may_contain: str = "") -> dict:
        text = ingredients.lower()
        if may_contain:
            text += " may contain " + may_contain.lower()

        token_ids = self.vocab.encode(text, self.max_len)
        input_tensor = torch.tensor([token_ids], dtype=torch.long)

        with torch.no_grad():
            logits, attn_weights = self.model(input_tensor)
            probs = torch.softmax(logits, dim=-1).squeeze(0)
            attn = attn_weights.squeeze(0)

        pred_idx = int(probs.argmax())
        label = LABELS[pred_idx]
        confidence = round(float(probs[pred_idx]) * 100, 1)

        # Real interpretability, not a fake explanation: report the actual
        # ingredient tokens the attention layer weighted most heavily.
        tokens = tokenize(text)[: self.max_len]
        weighted = [
            (self.vocab.token_at(tid), float(attn[i]))
            for i, tid in enumerate(token_ids[: len(tokens)])
        ]
        weighted = [(tok, w) for tok, w in weighted if tok not in (PAD, ",")]
        weighted.sort(key=lambda pair: pair[1], reverse=True)
        top_tokens = [tok for tok, _ in weighted[:4]]

        return {
            "status": label,
            "confidence": confidence,
            "top_tokens": top_tokens,
            "probabilities": {LABELS[i]: round(float(p) * 100, 1) for i, p in enumerate(probs)},
            "model": "trusttag-coeliac-nn-v2 (trained from scratch on 12,474 Open Food Facts products)",
        }


def main():
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("ingredients", type=str)
    parser.add_argument("--may-contain", type=str, default="")
    args = parser.parse_args()

    gluten_model = GlutenModel()
    result = gluten_model.predict(args.ingredients, args.may_contain)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
