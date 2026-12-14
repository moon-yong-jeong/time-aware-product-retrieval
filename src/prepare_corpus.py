"""
Build a timestamped, passage-level Pyserini corpus from Amazon Reviews 2023.

Input  : Electronics.jsonl.gz (reviews) + meta_Electronics.jsonl.gz (product metadata)
Output : <out>/corpus/docs.jsonl     Pyserini JsonCollection (one passage per line)
         <out>/products.jsonl        selected products (parent_asin, title, store, categories)
         <out>/review_timeline.csv   one row per review (parent_asin, timestamp_ms, date, rating)
                                     -> used later for recency / momentum features

Both input files are streamed line by line, so the multi-GB Electronics file never
has to fit in memory.

Example:
  python src/prepare_corpus.py \
      --reviews data/raw/Electronics.jsonl.gz \
      --meta    data/raw/meta_Electronics.jsonl.gz \
      --out     data/earbuds \
      --category-keyword "earbud" \
      --start 2020-01-01 --end 2023-09-30 \
      --min-rating-number 300 --min-reviews 50
"""
import argparse
import csv
import gzip
import json
import os
import re
import sys
import tempfile
from collections import Counter
from datetime import datetime, timezone

try:
    import orjson  # optional, ~3x faster parsing

    loads = orjson.loads
except ImportError:  # pragma: no cover
    loads = json.loads

ASIN_RE = re.compile(rb'"parent_asin":\s*"([^"]+)"')
SENT_SPLIT = re.compile(r"(?<=[.!?])\s+")
TAG_RE = re.compile(r"<[^>]+>")  # reviews contain <br /> etc.


def open_any(path):
    return gzip.open(path, "rb") if path.endswith(".gz") else open(path, "rb")


def to_ms(date_str, end_of_day=False):
    dt = datetime.strptime(date_str, "%Y-%m-%d").replace(tzinfo=timezone.utc)
    ms = int(dt.timestamp() * 1000)
    return ms + 86_399_999 if end_of_day else ms


def ms_to_date(ms):
    return datetime.fromtimestamp(ms / 1000, tz=timezone.utc).strftime("%Y-%m-%d")


def clean(text):
    return re.sub(r"\s+", " ", TAG_RE.sub(" ", text or "")).strip()


def _norm(text):
    return re.sub(r"[^a-z0-9]+", "", text.lower())


def title_is_redundant(title, body):
    """True when the review title just repeats the start of the body (common on Amazon:
    many titles are the first sentence, sometimes cut off with '...'). Keeping both
    would count those words twice in BM25."""
    t = _norm(title)
    return bool(t) and _norm(body[: len(title) + 20]).startswith(t)


def chunk_text(text, max_words):
    """Split a review into passages of at most ~max_words, on sentence boundaries."""
    words = text.split()
    if len(words) <= max_words:
        return [text]
    chunks, cur, cur_len = [], [], 0
    for sent in SENT_SPLIT.split(text):
        n = len(sent.split())
        if cur and cur_len + n > max_words:
            chunks.append(" ".join(cur))
            cur, cur_len = [], 0
        cur.append(sent)
        cur_len += n
    if cur:
        chunks.append(" ".join(cur))
    return chunks


def parse_first_available(details):
    """meta.details["Date First Available"] ("March 11, 2017") -> "2017-03-11" or None."""
    raw = (details or {}).get("Date First Available")
    if not raw:
        return None
    try:
        return datetime.strptime(raw.strip(), "%B %d, %Y").strftime("%Y-%m-%d")
    except ValueError:
        return None


# Pass 1: choose products from metadata
def select_products(meta_path, keywords, min_rating_number, max_products):
    kws = [k.lower() for k in keywords]
    picked = {}
    with open_any(meta_path) as f:
        for i, line in enumerate(f, 1):
            m = loads(line)
            cats = [c.lower() for c in (m.get("categories") or [])]
            title = m.get("title") or ""
            haystack = " | ".join(cats)
            if not any(k in haystack for k in kws):
                continue
            if (m.get("rating_number") or 0) < min_rating_number:
                continue
            picked[m["parent_asin"]] = {
                "parent_asin": m["parent_asin"],
                "title": title,
                "store": m.get("store"),
                "categories": m.get("categories"),
                "rating_number": m.get("rating_number"),
                "features": m.get("features") or [],
                # Recency uses this date when it predates the first review.
                "date_first_available": parse_first_available(m.get("details")),
            }
            if i % 200_000 == 0:
                print(f"  meta lines read: {i:,}  selected: {len(picked):,}", file=sys.stderr)
    if max_products and len(picked) > max_products:
        top = sorted(picked.values(), key=lambda p: -(p["rating_number"] or 0))[:max_products]
        picked = {p["parent_asin"]: p for p in top}
    return picked


# Pass 2: stream reviews, keep only selected products inside the date window
def collect_reviews(reviews_path, asins, start_ms, end_ms, tmp_path):
    asin_bytes = {a.encode() for a in asins}
    counts = Counter()
    kept = 0
    with open_any(reviews_path) as f, open(tmp_path, "wb") as out:
        for i, line in enumerate(f, 1):
            m = ASIN_RE.search(line)  # cheap pre-filter before full JSON parse
            if not m or m.group(1) not in asin_bytes:
                continue
            r = loads(line)
            ts = r.get("timestamp") or r.get("sort_timestamp")
            if ts is None or not (start_ms <= ts <= end_ms):
                continue
            counts[r["parent_asin"]] += 1
            out.write(line if line.endswith(b"\n") else line + b"\n")
            kept += 1
            if i % 2_000_000 == 0:
                print(f"  review lines read: {i:,}  kept: {kept:,}", file=sys.stderr)
    return counts


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--reviews", required=True)
    ap.add_argument("--meta", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--category-keyword", action="append", default=None,
                    help="substring matched against meta.categories (repeatable). default: earbud")
    ap.add_argument("--start", default="2020-01-01")
    ap.add_argument("--end", default="2023-09-30")
    ap.add_argument("--min-rating-number", type=int, default=300,
                    help="skip long-tail products using meta.rating_number (all-time ratings)")
    ap.add_argument("--max-products", type=int, default=0, help="cap on products (0 = no cap)")
    ap.add_argument("--min-reviews", type=int, default=50,
                    help="min reviews inside the date window for a product to be kept")
    ap.add_argument("--max-words", type=int, default=120, help="passage length cap in words")
    ap.add_argument("--min-words", type=int, default=5, help="drop reviews shorter than this")
    ap.add_argument("--prepend-product-title", action="store_true",
                    help="also put the product title into every passage's searchable text. Off by "
                         "default: Amazon titles are keyword-stuffed, so with titles every passage "
                         "of a product matches the query and ranking collapses to title matching.")
    args = ap.parse_args()
    keywords = args.category_keyword or ["earbud"]

    os.makedirs(os.path.join(args.out, "corpus"), exist_ok=True)
    start_ms, end_ms = to_ms(args.start), to_ms(args.end, end_of_day=True)

    print(f"[1/3] selecting products (categories ~ {keywords})", file=sys.stderr)
    products = select_products(args.meta, keywords, args.min_rating_number, args.max_products)
    print(f"      candidate products: {len(products):,}", file=sys.stderr)
    if not products:
        sys.exit("No products matched. Check --category-keyword / --min-rating-number.")

    print(f"[2/3] streaming reviews {args.start} .. {args.end}", file=sys.stderr)
    fd, tmp_path = tempfile.mkstemp(suffix=".jsonl", dir=args.out)
    os.close(fd)
    try:
        counts = collect_reviews(args.reviews, products.keys(), start_ms, end_ms, tmp_path)
        keep = {a for a, c in counts.items() if c >= args.min_reviews}
        print(f"      products with >= {args.min_reviews} reviews in window: {len(keep):,}", file=sys.stderr)

        print("[3/3] writing corpus", file=sys.stderr)
        n_reviews = n_passages = 0
        with open(tmp_path, "rb") as f, \
                open(os.path.join(args.out, "corpus", "docs.jsonl"), "w", encoding="utf-8") as docs, \
                open(os.path.join(args.out, "review_timeline.csv"), "w", newline="") as tl:
            w = csv.writer(tl)
            w.writerow(["review_id", "parent_asin", "timestamp_ms", "date", "rating", "verified", "helpful_vote"])
            for line in f:
                r = loads(line)
                asin = r["parent_asin"]
                if asin not in keep:
                    continue
                ts = r.get("timestamp") or r.get("sort_timestamp")
                rid = f"r{n_reviews:08d}"
                date = ms_to_date(ts)
                w.writerow([rid, asin, ts, date, r.get("rating"), r.get("verified_purchase"),
                            r.get("helpful_vote", r.get("helpful_votes", 0))])
                n_reviews += 1

                body = clean(r.get("text"))
                if len(body.split()) < args.min_words:
                    continue
                title = clean(r.get("title"))
                dup_title = title_is_redundant(title, body)
                ptitle = products[asin]["title"]
                for j, chunk in enumerate(chunk_text(body, args.max_words)):
                    head = f"{title}. " if (j == 0 and title and not dup_title) else ""
                    docs.write(json.dumps({
                        "id": f"{rid}_p{j}",
                        # searchable text = review title + review body only (see --prepend-product-title)
                        "contents": (f"{ptitle}. " if args.prepend_product_title else "") + f"{head}{chunk}",
                        "parent_asin": asin,
                        "product_title": ptitle,  # stored for display only, not searched
                        "review_id": rid,
                        "timestamp_ms": ts,
                        "date": date,
                        "rating": r.get("rating"),
                    }, ensure_ascii=False) + "\n")
                    n_passages += 1
    finally:
        os.remove(tmp_path)

    with open(os.path.join(args.out, "products.jsonl"), "w", encoding="utf-8") as f:
        for a in sorted(keep):
            p = dict(products[a], reviews_in_window=counts[a])
            f.write(json.dumps(p, ensure_ascii=False) + "\n")

    print(f"done: {len(keep):,} products, {n_reviews:,} reviews, {n_passages:,} passages -> {args.out}",
          file=sys.stderr)


if __name__ == "__main__":
    main()
