"""
Train the from-scratch gluten classifier and write artifacts to
model/artifacts/ (model.pt, vocab.json, metrics.json).

Usage:
    python train.py --epochs 12
"""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.metrics import classification_report, confusion_matrix
from sklearn.utils.class_weight import compute_class_weight
from torch.utils.data import DataLoader

from model.dataset import LABEL_TO_ID, LABELS, IngredientDataset
from model.net import GlutenAttentionClassifier
from model.vocab import Vocab

ARTIFACT_DIR = Path("model/artifacts")


def load_split(name: str) -> tuple[list[str], list[str]]:
    df = pd.read_csv(f"data/{name}.csv")
    return df["text"].astype(str).tolist(), df["label"].tolist()


def evaluate(model, loader, device) -> tuple[float, list[int], list[int]]:
    model.eval()
    all_preds, all_labels = [], []
    total_loss, n_batches = 0.0, 0
    criterion = nn.CrossEntropyLoss()
    with torch.no_grad():
        for token_ids, labels in loader:
            token_ids, labels = token_ids.to(device), labels.to(device)
            logits, _ = model(token_ids)
            loss = criterion(logits, labels)
            total_loss += loss.item()
            n_batches += 1
            preds = logits.argmax(dim=-1)
            all_preds.extend(preds.cpu().tolist())
            all_labels.extend(labels.cpu().tolist())
    return total_loss / max(n_batches, 1), all_preds, all_labels


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--epochs", type=int, default=12)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--max-len", type=int, default=64)
    parser.add_argument("--embed-dim", type=int, default=96)
    parser.add_argument("--hidden-dim", type=int, default=96)
    args = parser.parse_args()

    ARTIFACT_DIR.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"device: {device}")

    train_texts, train_labels = load_split("train")
    val_texts, val_labels = load_split("val")
    test_texts, test_labels = load_split("test")

    vocab = Vocab.build(train_texts, min_freq=2)
    print(f"vocab size: {len(vocab)}")

    train_ds = IngredientDataset(train_texts, train_labels, vocab, args.max_len)
    val_ds = IngredientDataset(val_texts, val_labels, vocab, args.max_len)
    test_ds = IngredientDataset(test_texts, test_labels, vocab, args.max_len)

    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True)
    val_loader = DataLoader(val_ds, batch_size=args.batch_size)
    test_loader = DataLoader(test_ds, batch_size=args.batch_size)

    model = GlutenAttentionClassifier(
        vocab_size=len(vocab), embed_dim=args.embed_dim, hidden_dim=args.hidden_dim
    ).to(device)

    # Coeliac safety: a false "SAFE" on an actually-unsafe product is the
    # worst failure mode, and UNSAFE/CAUTION are naturally the minority
    # classes in a general grocery catalogue — so weight the loss by
    # inverse class frequency rather than treating all three as equally
    # common.
    class_weights = compute_class_weight(
        class_weight="balanced", classes=np.arange(len(LABELS)),
        y=np.array([LABEL_TO_ID[l] for l in train_labels]),
    )
    class_weights_t = torch.tensor(class_weights, dtype=torch.float32, device=device)
    criterion = nn.CrossEntropyLoss(weight=class_weights_t)
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)

    best_val_loss = float("inf")
    best_state = None

    for epoch in range(1, args.epochs + 1):
        model.train()
        running_loss = 0.0
        for token_ids, labels in train_loader:
            token_ids, labels = token_ids.to(device), labels.to(device)
            optimizer.zero_grad()
            logits, _ = model(token_ids)
            loss = criterion(logits, labels)
            loss.backward()
            optimizer.step()
            running_loss += loss.item()

        val_loss, val_preds, val_labels_ids = evaluate(model, val_loader, device)
        print(
            f"epoch {epoch:2d}  train_loss={running_loss / len(train_loader):.4f}  "
            f"val_loss={val_loss:.4f}"
        )

        if val_loss < best_val_loss:
            best_val_loss = val_loss
            best_state = {k: v.clone() for k, v in model.state_dict().items()}

    if best_state is not None:
        model.load_state_dict(best_state)

    test_loss, test_preds, test_labels_ids = evaluate(model, test_loader, device)
    report = classification_report(
        test_labels_ids, test_preds, target_names=LABELS, output_dict=True, zero_division=0
    )
    cm = confusion_matrix(test_labels_ids, test_preds).tolist()

    print("\n=== Test set report ===")
    print(classification_report(test_labels_ids, test_preds, target_names=LABELS, zero_division=0))
    print("Confusion matrix (rows=actual, cols=predicted), order SAFE/CAUTION/UNSAFE:")
    for row in cm:
        print(row)

    torch.save(
        {
            "model_state": model.state_dict(),
            "embed_dim": args.embed_dim,
            "hidden_dim": args.hidden_dim,
            "vocab_size": len(vocab),
            "max_len": args.max_len,
        },
        ARTIFACT_DIR / "model.pt",
    )
    vocab.save(ARTIFACT_DIR / "vocab.json")
    (ARTIFACT_DIR / "metrics.json").write_text(
        json.dumps({"test_report": report, "confusion_matrix": cm, "labels": LABELS}, indent=2)
    )
    print(f"\nSaved artifacts to {ARTIFACT_DIR}/")


if __name__ == "__main__":
    main()
