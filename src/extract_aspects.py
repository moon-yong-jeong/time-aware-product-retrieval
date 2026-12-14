"""
Scan the passage corpus once and record, for every review, which aspects it talks
about and whether positively or negatively (see aspects.py).

Output: <data>/aspect_mentions.csv  (review_id, parent_asin, day, aspect, polarity)
  polarity = +1 / -1 per (review, aspect): the sign of positive minus negative clauses
  across the review's passages. Reviews that only mention an aspect neutrally, or
  exactly balance out, are not written.

This is slow-ish (sentiment over a few million clauses), so it runs on all CPU cores
and only needs to be done once per corpus.

Example:
  python src/extract_aspects.py --data data/earbuds
"""
import argparse
import csv
import json
import os
import sys
import time
from multiprocessing import Pool, cpu_count

from aspects import review_aspects

DAY_MS = 86_400_000


def _work(lines):
    out = []
    for line in lines:
        d = json.loads(line)
        asp = review_aspects(d["contents"])
        if asp:
            out.append((d["review_id"], d["parent_asin"], int(d["timestamp_ms"]) // DAY_MS, asp))
    return out


def _chunks(path, size):
    buf = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            buf.append(line)
            if len(buf) == size:
                yield buf
                buf = []
    if buf:
        yield buf


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", required=True)
    ap.add_argument("--workers", type=int, default=max(1, cpu_count() - 1))
    ap.add_argument("--chunk", type=int, default=5000)
    args = ap.parse_args()

    docs = os.path.join(args.data, "corpus", "docs.jsonl")
    agg = {}  # (review_id, aspect) -> [asin, day, pos, neg]
    t0, n = time.time(), 0
    with Pool(args.workers) as pool:
        for res in pool.imap(_work, _chunks(docs, args.chunk)):
            n += args.chunk
            for rid, asin, day, asp in res:
                for a, (p, q) in asp.items():
                    e = agg.setdefault((rid, a), [asin, day, 0, 0])
                    e[2] += p
                    e[3] += q
            if n % 100_000 == 0:
                print(f"  passages: {n:,}  ({time.time() - t0:.0f}s)", file=sys.stderr)

    out_path = os.path.join(args.data, "aspect_mentions.csv")
    counts = {}
    with open(out_path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["review_id", "parent_asin", "day", "aspect", "polarity"])
        for (rid, a), (asin, day, p, q) in sorted(agg.items()):
            if p == q:
                continue
            pol = 1 if p > q else -1
            w.writerow([rid, asin, day, a, pol])
            c = counts.setdefault(a, [0, 0])
            c[0 if pol > 0 else 1] += 1
    print(f"done in {time.time() - t0:.0f}s -> {out_path}", file=sys.stderr)
    for a, (p, q) in sorted(counts.items()):
        print(f"  {a:11s} positive {p:8,}  negative {q:7,}  ({p / (p + q):.0%} positive)", file=sys.stderr)


if __name__ == "__main__":
    main()
