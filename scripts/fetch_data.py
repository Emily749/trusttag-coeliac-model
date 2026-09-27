"""
Pull a gluten-labeled slice of Open Food Facts for training.

We only take the English ingredients text as model INPUT. The label is
derived from `allergens_tags` / `traces_tags` (whether the product's
declared allergens or precautionary "may contain" statements mention
gluten) — those come from retailer/manufacturer declarations, not from
the model, so this is a legitimate label source: the model still has to
learn to read the raw ingredients text itself, it never sees the tags.

Usage:
    python scripts/fetch_data.py --target 4500 --out data/raw_products.jsonl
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
HEADERS = {"User-Agent": "TrustTagCoeliacModel/0.1 (IOT6000 coursework project)"}

# The free public API 503s intermittently under load (it's a volunteer-run
# service, not a paid tier), and it's dramatically more likely to have
# ingredients_text_en filled in for English-market products — so we filter
# server-side by country rather than relying on the `lang` field. Several
# countries both widens the pool and means one country's rate-limiting
# doesn't stall the whole run.
COUNTRIES = ["United Kingdom", "Ireland", "United States", "Australia", "Canada"]


def fetch_page(page: int, country: str, max_retries: int = 4) -> list[dict]:
    params = {
        "fields": FIELDS,
        "page_size": PAGE_SIZE,
        "page": page,
        "countries_tags_en": country,
    }

    for attempt in range(max_retries):
        try:
            resp = requests.get(SEARCH_URL, params=params, headers=HEADERS, timeout=30)
            resp.raise_for_status()
            return resp.json().get("products", [])
        except requests.RequestException as exc:
            wait = min(2 ** attempt, 10)
            print(f"  {country} page {page} attempt {attempt + 1} failed ({exc}); retrying in {wait}s", file=sys.stderr)
            time.sleep(wait)
    return None  # distinguish "gave up after retries" from "no more results"


def is_usable(product: dict) -> bool:
    text = (product.get("ingredients_text_en") or "").strip()
    return len(text) >= 8


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--target", type=int, default=4500, help="number of usable rows to collect")
    parser.add_argument("--out", type=str, default="data/raw_products.jsonl")
    args = parser.parse_args()

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    seen_codes = set()
    collected = 0

    with out_path.open("w", encoding="utf-8") as f:
        for country in COUNTRIES:
            page = 1
            consecutive_failures = 0
            true_end_of_results = False

            while collected < args.target and page <= 400 and consecutive_failures < 8:
                products = fetch_page(page, country)

                if products is None:
                    consecutive_failures += 1
                    page += 1  # skip past a page that never came through rather than stalling
                    continue
                consecutive_failures = 0

                if not products:
                    true_end_of_results = True
                    break

                for product in products:
                    code = product.get("code")
                    if not code or code in seen_codes:
                        continue
                    seen_codes.add(code)
                    if is_usable(product):
                        f.write(json.dumps(product) + "\n")
                        collected += 1

                page += 1
                print(f"[{country}] page {page}: {collected}/{args.target} usable rows collected", flush=True)

                if collected >= args.target:
                    break

                time.sleep(0.5)  # be polite to a free, volunteer-run API

            status = "exhausted" if true_end_of_results else "moved on"
            print(f"-- {country}: {status} at page {page} --", flush=True)

            if collected >= args.target:
                break

    print(f"Done. Wrote {collected} usable rows to {out_path}")


if __name__ == "__main__":
    main()
