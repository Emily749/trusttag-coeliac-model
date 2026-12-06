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

# 1. Pull labeled data from Open Food Facts (~10-15 min, hits a free public
#    API — round-robins across countries and label-targeted queries so no
#    single query gets rate-limited long enough to stall the whole run;
#    --append adds to an existing data/raw_products.jsonl instead of
#    overwriting it)
python scripts/fetch_data.py --target 9000 --out data/raw_products.jsonl

# 2. Clean, label, and split into train/val/test
python scripts/build_dataset.py

# 3. Train the network from scratch and write model/artifacts/
python train.py --epochs 15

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

`POST /report` takes a wrong-verdict report from the extension (product
name, URL, label text, the verdict shown, and the verdict the shopper
expected). Reports are appended to `data/reports.jsonl` (gitignored) and
printed as `[report] …` lines so they show in the Render logs. The free
tier's disk is wiped on redeploy, so the logs are the copy that lasts.
The extension never sends the user's profile here.

## Training runs — results

**v1** (first pass): 3,684 products pulled by paginating five countries
with no targeting. **v2** (current): grew that to 12,474 products by
adding two *targeted* mining passes — querying Open Food Facts directly
for `traces_tags=en:gluten` and `allergens_tags=en:gluten` across seven
English-speaking markets, instead of hoping a plain pull would happen to
surface enough of each class. That's the main lesson worth keeping from
this: **the fix for a badly imbalanced class is usually a better query,
not more of the same query.** Full numbers in `model/artifacts/metrics.json`.

| class   | v1 f1 (n=536 test) | v2 f1 (n=1817 test) |
|---------|---------------------|----------------------|
| SAFE    | 0.94                | 0.81                 |
| CAUTION | 0.28 (13 examples!) | 0.70 (359 examples)  |
| UNSAFE  | 0.91                | 0.93                 |
| **macro avg** | **0.71**      | **0.81**             |

Raw accuracy actually *dropped* (90.5% → 84.4%) between v1 and v2 — that's
expected and not a regression: v1's accuracy was inflated by a CAUTION
class so small the model could get it almost entirely wrong for free.
Macro-F1 (which weights all three classes equally) is the more honest
number, and it improved. Confusion matrix (rows=actual, cols=predicted,
order SAFE/CAUTION/UNSAFE):

```
[409,  75,   5]
[ 77, 273,   9]
[ 41,  77, 851]
```

The safety-relevant number: of 969 actually-UNSAFE test products, 41
(4.2%) were predicted SAFE — the worst failure mode for this tool. That's
down from 7.2% in v1, but not zero, and worth treating as the headline
metric to keep pushing on rather than overall accuracy.

## Known limitations (be upfront about these)

- **The label source has real gaps**, and growing the dataset only
  partially closes them. `python predict.py "Malt vinegar (from barley),
  water."` now comes back SAFE at 45% confidence vs. 42% UNSAFE — v1 was
  confidently wrong (93% SAFE), v2 is honestly unsure, which is real
  progress, but it's still not reliably right. Many malt vinegar products
  in Open Food Facts simply aren't tagged `en:gluten` in `allergens_tags`,
  so some fraction of what the model was trained on was itself mislabeled.
  Closing this the rest of the way needs either hand-verified examples of
  known gluten aliases added on top of the scraped data, or a cleaner
  label source than crowd-sourced allergen tags.
- The dataset is still skewed toward whatever Open Food Facts happens to
  have well-documented for English-speaking markets — it is **not** a
  curated, dietitian-reviewed gluten dataset.
- A trained classifier's "reasoning" (top attended tokens) is a
  correlational signal, not a causal explanation — it's a genuinely
  different (and generally less articulate) kind of interpretability
  than what an LLM given the same ingredients could produce in prose.
- This has not been reviewed by anyone qualified to certify a coeliac
  safety tool. Don't treat its output as medical advice.

## Data licence and attribution

The training data in `data/` comes from [Open Food Facts](https://world.openfoodfacts.org/),
made available under the [Open Database License (ODbL) v1.0](https://opendatacommons.org/licenses/odbl/1-0/).
Individual product contents are under the
[Database Contents License](https://opendatacommons.org/licenses/dbcl/1-0/).
The derived train/val/test CSVs in this repo are shared under the same ODbL terms.
