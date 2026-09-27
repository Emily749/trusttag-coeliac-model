"""
Pull a gluten-labeled slice of Open Food Facts for training.

We only take the English ingredients text as model INPUT. The label is
derived from `allergens_tags` / `traces_tags` (whether the product's
declared allergens or precautionary "may contain" statements mention
gluten) — those come from retailer/manufacturer declarations, not from
the model, so this is a legitimate label source: the model still has to
learn to read the raw ingredients text itself, it never sees the tags.

The first pass of this script just paginated one country at a time and
consistently hit ~19 pages before Open Food Facts' free API started
503-ing for a while (a session-level rate limit, not a per-country one).
This version instead round-robins across many (strategy, country) combos
— including two queries that directly target `traces_tags=en:gluten` and
`allergens_tags=en:gluten` — so no single combo gets hammered long enough
to trip the limit, and the CAUTION class (previously only ~2% of the
dataset) gets deliberately mined rather than hoped for.

Usage:
    python scripts/fetch_data.py --target 9000 --out data/raw_products.jsonl
"""

import argparse
import json
import sys
import time
from pathlib import Path

import requests

SEARCH_URL = "https://world.openfoodfacts.org/api/v2/search"
FIELDS = "code,product_name,ingredients_text_en,allergens_tags,traces_tags,lang"
PAGE_SIZE = 100
HEADERS = {"User-Agent": "TrustTagCoeliacModel/0.2 (IOT6000 coursework project)"}
PAGES_PER_COMBO = 14  # roughly where the previous run started degrading
MAX_CONSECUTIVE_FAILURES = 4

COUNTRIES = [
    "United Kingdom",
    "Ireland",
    "United States",
    "Australia",
    "Canada",
    "New Zealand",
    "South Africa",
]

# name -> extra query params. "general" gives broad SAFE/UNSAFE coverage;
# the other two directly target the allergen/trace signal we care about,
# which is what actually fixes class imbalance instead of hoping for it.
STRATEGIES = {
    "general": {},
    "traces_gluten": {"traces_tags": "en:gluten"},
    "allergens_gluten": {"allergens_tags": "en:gluten"},
}


def fetch_page(page: int, country: str, strategy_params: dict, max_retries: int = 4) -> list[dict] | None:
    params = {
        "fields": FIELDS,
        "page_size": PAGE_SIZE,
        "page": page,
        "countries_tags_en": country,
        **strategy_params,
    }

    for attempt in range(max_retries):
        try:
            resp = requests.get(SEARCH_URL, params=params, headers=HEADERS, timeout=30)
            resp.raise_for_status()
            return resp.json().get("products", [])
        except requests.RequestException as exc:
            wait = min(2**attempt, 8)
            print(f"    attempt {attempt + 1} failed ({exc}); retrying in {wait}s", file=sys.stderr)
            time.sleep(wait)
    return None  # gave up after retries — distinct from "no more results"


def is_usable(product: dict) -> bool:
    return len((product.get("ingredients_text_en") or "").strip()) >= 8


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--target", type=int, default=9000, help="number of usable rows to collect")
    parser.add_argument("--out", type=str, default="data/raw_products.jsonl")
    parser.add_argument("--append", action="store_true", help="add to an existing file instead of overwriting")
    args = parser.parse_args()

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    seen_codes: set[str] = set()
    if args.append and out_path.exists():
        with out_path.open(encoding="utf-8") as f:
            for line in f:
                code = json.loads(line).get("code")
                if code:
                    seen_codes.add(code)
        print(f"Resuming: {len(seen_codes)} codes already collected.")

    collected = 0
    combos = [(strategy, country) for strategy in STRATEGIES for country in COUNTRIES]

    mode = "a" if args.append else "w"
    with out_path.open(mode, encoding="utf-8") as f:
        for strategy_name, country in combos:
            if collected >= args.target:
                break

            strategy_params = STRATEGIES[strategy_name]
            page = 1
            consecutive_failures = 0
            combo_hits = 0

            while (
                collected < args.target
                and page <= PAGES_PER_COMBO
                and consecutive_failures < MAX_CONSECUTIVE_FAILURES
            ):
                products = fetch_page(page, country, strategy_params)

                if products is None:
                    consecutive_failures += 1
                    page += 1
                    continue
                consecutive_failures = 0

                if not products:
                    break  # genuinely out of results for this combo

                for product in products:
                    code = product.get("code")
                    if not code or code in seen_codes:
                        continue
                    seen_codes.add(code)
                    if is_usable(product):
                        f.write(json.dumps(product) + "\n")
                        collected += 1
                        combo_hits += 1

                page += 1
                time.sleep(0.4)  # be polite to a free, volunteer-run API

            print(
                f"[{strategy_name} / {country}] +{combo_hits} rows "
                f"(total {collected}/{args.target})",
                flush=True,
            )

    print(f"Done. Wrote {collected} new usable rows to {out_path} ({len(seen_codes)} total codes seen)")


if __name__ == "__main__":
    main()
