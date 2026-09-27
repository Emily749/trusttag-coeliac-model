# TrustTag Coeliac — model

A gluten-safety classifier trained **from scratch** — random-initialised
embeddings, no pretrained weights, no fine-tuning of an existing model —
on real product data. This is the piece that turns the rest of the
IOT6000 TrustTag Coeliac project from a mockup into something with an
actual trained model behind it.

## What "from scratch" means here

- **Data**: pulled directly from the [Open Food Facts](https://world.openfoodfacts.org/)
  API (`scripts/fetch_data.py`) — real ingredient lists from real
  products, not synthetic examples.
- **Labels**: derived from each product's own `allergens_tags` /
  `traces_tags` (whether *the manufacturer* declared gluten as an
  ingredient vs. only a "may contain" trace). The model never sees those
  tags — only the raw ingredients text — so it has to learn to recognise
  gluten sources itself.
- **Architecture** (`model/net.py`): embedding layer → bidirectional LSTM
  → additive attention pooling → linear classifier, 3-way (SAFE / CAUTION
  / UNSAFE). Every weight starts random and is trained only on this
  dataset — no pretrained embeddings, no pretrained language model.
- **The attention layer isn't decorative.** It gives a real per-token
  weight, so at inference time the model reports which ingredient tokens
  it actually attended to most — a genuine (if rougher) analogue of the
  reasoning bullets the mocked version faked with if/else rules.

## Pipeline

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

# 1. Pull labeled data from Open Food Facts (~5-10 min, hits a free public API)
python scripts/fetch_data.py --target 4500 --out data/raw_products.jsonl

# 2. Clean, label, and split into train/val/test
python scripts/build_dataset.py

# 3. Train the network from scratch and write model/artifacts/
python train.py --epochs 12

# 4. Try it
python predict.py "wheat flour, sugar, malt extract"
```

## Serving it

```bash
uvicorn serve:app --reload --port 8000
```

`trusttag-coeliac-demo`'s `/api/verdict` route calls `POST /predict` on
this server when it's running (`ML_SERVICE_URL` env var), and falls back
to its own mocked heuristic when it isn't — see that repo's README.

## First training run — results

3,684 English-market products pulled from Open Food Facts (UK, Ireland,
US, Australia, Canada), split 70/15/15 train/val/test, 15 epochs, ~2.5k
training examples. Full numbers in `model/artifacts/metrics.json`.

| class   | precision | recall | f1   | support |
|---------|-----------|--------|------|---------|
| SAFE    | 0.95      | 0.93   | 0.94 | 356     |
| CAUTION | 0.22      | 0.38   | 0.28 | 13      |
| UNSAFE  | 0.91      | 0.90   | 0.91 | 167     |

Overall test accuracy: **90.5%**.

## Known limitations (be upfront about these)

- **CAUTION is badly under-represented** — only 85 examples in the whole
  dataset (products whose *only* gluten signal is a "may contain" trace,
  not a real ingredient). With 13 test examples its metrics are noisy;
  don't read much into that row.
- **The label source has real gaps.** `python predict.py "Malt vinegar
  (from barley), water."` currently comes back SAFE, which is wrong —
  barley malt vinegar is a real gluten source. This traces back to Open
  Food Facts: many malt vinegar products in the pulled data simply aren't
  tagged `en:gluten` in `allergens_tags`, so the model was never shown a
  labeled example telling it otherwise. This is a genuine, unfixed gap in
  the current model, not a cherry-picked worst case — it's exactly the
  kind of failure a bigger/better-curated dataset (or a human-reviewed
  set of known aliases added as extra training examples) would need to
  close before this could be trusted.
- The dataset generally is skewed toward whatever Open Food Facts happens
  to have well-documented for English-speaking markets — it is **not** a
  curated, dietitian-reviewed gluten dataset. Treat the numbers above as
  a first-pass baseline, not a safety certification.
- A trained classifier's "reasoning" (top attended tokens) is a
  correlational signal, not a causal explanation — it's a genuinely
  different (and generally less articulate) kind of interpretability
  than what an LLM given the same ingredients could produce in prose.
- This has not been reviewed by anyone qualified to certify a coeliac
  safety tool. Don't treat its output as medical advice.
