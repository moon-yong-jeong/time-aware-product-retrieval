"""
Reference-date product search on top of Pyserini BM25.

Pipeline:  query -> BM25 passage retrieval -> drop passages dated after the reference
           date -> aggregate passage scores per product -> ranked products

Two ways to apply the reference date:
  * snapshot index (preferred for experiments): data/<x>/indexes/snap_<date> exists,
    so the index itself only contains the past.
  * full index + post-filter (any date, e.g. a UI slider): retrieve from the full
    index, discard future passages, and widen k until enough past passages remain.
    Note: IDF here still reflects the whole corpus (a known, documented limitation).

Example:
  python src/temporal_search.py --data data/earbuds --date 2022-07-01 \
      --query "noise cancelling earbuds with long battery life"
"""
import argparse
import json
import os
from collections import defaultdict

os.environ.setdefault("OPENAI_API_KEY", "unused")  # pyserini 1.x imports an OpenAI client eagerly
from pyserini.search.lucene import LuceneSearcher  # noqa: E402

from prepare_corpus import to_ms  # noqa: E402

AGGREGATORS = ("padded_mean", "max", "mean_top3", "sum_top3")


def aggregate(scores, how, n=5, floor=0.0):
    """Aggregate one product's retrieved passage scores.

    The default averages its top n scores and fills missing slots with the
    lowest retrieved score. The other modes serve as evaluation baselines.
    """
    s = sorted(scores, reverse=True)
    if how == "padded_mean":
        top = s[:n] + [floor] * max(0, n - len(s))
        return sum(top) / n
    if how == "max":
        return s[0]
    top = s[:3]
    if how == "mean_top3":
        return sum(top) / len(top)
    if how == "sum_top3":
        return sum(top)
    raise ValueError(how)


class TemporalProductSearcher:
    def __init__(self, data_dir, k1=0.9, b=0.4):
        self.data_dir = data_dir
        self.k1, self.b = k1, b
        self.products = {}
        with open(os.path.join(data_dir, "products.jsonl"), encoding="utf-8") as f:
            for line in f:
                p = json.loads(line)
                self.products[p["parent_asin"]] = p
        self._searchers = {}

    def _searcher(self, name):
        if name not in self._searchers:
            s = LuceneSearcher(os.path.join(self.data_dir, "indexes", name))
            s.set_bm25(self.k1, self.b)
            self._searchers[name] = s
        return self._searchers[name]

    def has_snapshot(self, date):
        return os.path.isdir(os.path.join(self.data_dir, "indexes", f"snap_{date}"))

    def search_passages(self, query, ref_date, min_hits=300, k_start=1000, k_max=50_000,
                        use_snapshot=True):
        """Return BM25 passage hits dated on/before ref_date: list of (score, doc_dict)."""
        cutoff = to_ms(ref_date, end_of_day=True)
        if use_snapshot and self.has_snapshot(ref_date):
            searcher, k, mode = self._searcher(f"snap_{ref_date}"), k_start, "snapshot"
        else:
            searcher, k, mode = self._searcher("full"), k_start, "post-filter"

        while True:
            hits = searcher.search(query, k=k)
            past = []
            for h in hits:
                doc = json.loads(searcher.doc(h.docid).raw())
                if doc["timestamp_ms"] <= cutoff:
                    past.append((h.score, doc))
            exhausted = len(hits) < k
            if mode == "snapshot" or len(past) >= min_hits or exhausted or k >= k_max:
                return past, mode
            k = min(k * 4, k_max)  # too many future passages: widen the net

    def search(self, query, ref_date, top=10, agg="padded_mean", agg_n=5, **kw):
        passages, mode = self.search_passages(query, ref_date, **kw)
        if not passages:
            return [], mode
        floor = min(s for s, _ in passages)
        by_product = defaultdict(list)
        for score, doc in passages:
            by_product[doc["parent_asin"]].append((score, doc))

        results = []
        for asin, items in by_product.items():
            items.sort(key=lambda x: -x[0])
            results.append({
                "parent_asin": asin,
                "title": self.products.get(asin, {}).get("title", asin),
                "score": aggregate([s for s, _ in items], agg, n=agg_n, floor=floor),
                "matched_passages": len(items),
                "best_passage": items[0][1]["contents"],
                "best_passage_date": items[0][1]["date"],
            })
        results.sort(key=lambda r: -r["score"])
        return results[:top], mode


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", required=True)
    ap.add_argument("--query", required=True)
    ap.add_argument("--date", required=True, help="reference date YYYY-MM-DD")
    ap.add_argument("--top", type=int, default=10)
    ap.add_argument("--agg", choices=AGGREGATORS, default="padded_mean")
    ap.add_argument("--agg-n", type=int, default=5, help="top-n passages per product for padded_mean")
    ap.add_argument("--no-snapshot", action="store_true", help="force full index + post-filter")
    ap.add_argument("--json", action="store_true")
    args = ap.parse_args()

    tps = TemporalProductSearcher(args.data)
    results, mode = tps.search(args.query, args.date, top=args.top, agg=args.agg, agg_n=args.agg_n,
                               use_snapshot=not args.no_snapshot)
    if args.json:
        print(json.dumps({"mode": mode, "results": results}, indent=2, ensure_ascii=False))
        return
    print(f'query="{args.query}"  reference_date={args.date}  mode={mode}\n')
    for i, r in enumerate(results, 1):
        snippet = r["best_passage"][:140].replace("\n", " ")
        print(f"{i:2d}. {r['score']:7.3f}  {r['title'][:60]}  ({r['matched_passages']} passages)")
        print(f"      [{r['best_passage_date']}] {snippet}...")


if __name__ == "__main__":
    main()
