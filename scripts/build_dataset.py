"""
Turn raw Open Food Facts records into a labeled, split dataset.

Label source (NOT seen by the model at train/inference time — only used
to produce the target column):
    UNSAFE  — "en:gluten" appears in allergens_tags (a declared ingredient)
    CAUTION — "en:gluten" appears in traces_tags, but not allergens_tags
              (a "may contain" precaution only)
    SAFE    — neither

Model input is ONLY `ingredients_text_en`. The point of training a model
at all is that it has to learn to recognise gluten sources (and their
aliases) from the ingredient text itself — the allergen tags are the
teacher's answer key, not something the model gets to read.
"""

import argparse
import json
import re
from pathlib import Path

import pandas as pd
from sklearn.model_selection import train_test_split

WHITESPACE_RE = re.compile(r"\s+")


def clean_text(text: str) -> str:
    text = text.lower()
    text = re.sub(r"[^a-z0-9,.\-%\s]", " ", text)
    text = WHITESPACE_RE.sub(" ", text).strip()
    return text


def label_row(allergens_tags: list, traces_tags: list) -> str:
    if "en:gluten" in (allergens_tags or []):
        return "UNSAFE"
    if "en:gluten" in (traces_tags or []):
        return "CAUTION"
    return "SAFE"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--infile", type=str, default="data/raw_products.jsonl")
    parser.add_argument("--outdir", type=str, default="data")
    parser.add_argument("--val-frac", type=float, default=0.15)
    parser.add_argument("--test-frac", type=float, default=0.15)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    rows = []
    with open(args.infile, encoding="utf-8") as f:
        for line in f:
            product = json.loads(line)
            text = clean_text(product.get("ingredients_text_en") or "")
            if len(text) < 8:
                continue
            label = label_row(product.get("allergens_tags"), product.get("traces_tags"))
            rows.append({"code": product.get("code"), "text": text, "label": label})

    df = pd.DataFrame(rows).drop_duplicates(subset="text").reset_index(drop=True)
    print("Class distribution (full set):")
    print(df["label"].value_counts())

    train_df, rest_df = train_test_split(
        df, test_size=args.val_frac + args.test_frac, stratify=df["label"], random_state=args.seed
    )
    val_frac_of_rest = args.val_frac / (args.val_frac + args.test_frac)
    val_df, test_df = train_test_split(
        rest_df, test_size=1 - val_frac_of_rest, stratify=rest_df["label"], random_state=args.seed
    )

    outdir = Path(args.outdir)
    train_df.to_csv(outdir / "train.csv", index=False)
    val_df.to_csv(outdir / "val.csv", index=False)
    test_df.to_csv(outdir / "test.csv", index=False)

    print(f"\ntrain={len(train_df)} val={len(val_df)} test={len(test_df)}")
    for name, part in [("train", train_df), ("val", val_df), ("test", test_df)]:
        print(f"\n{name} distribution:")
        print(part["label"].value_counts())


if __name__ == "__main__":
    main()
