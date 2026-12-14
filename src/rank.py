"""
Time-aware product ranking: BM25 relevance fused with recency and momentum.

    score = alpha * BM25_norm + beta * Recency + gamma * Momentum_norm

  * BM25_norm     : product BM25 score (padded_mean of passages, see temporal_search.py)
                    min-max normalised over the candidate products of this query -> [0, 1]
  * Recency       : temporal_features.recency, already in [0, 1]
  * Momentum_norm : (momentum + 1) / 2 -> [0, 1]; cold-start products sit at 0.5 (neutral)

Candidates are the top `--candidates` products by BM25; the temporal signals only
re-order them, so a product has to be relevant before recency or momentum can help.
All three signals use only data dated on or before the reference date.

Ablation presets (--preset) match the planned experiments:
  bm25       alpha=1 beta=0   gamma=0
  recency    alpha=1 beta=B   gamma=0
  momentum   alpha=1 beta=0   gamma=G
  full       alpha=1 beta=B   gamma=G      (B, G = --beta / --gamma, defaults 0.2 / 0.3)

Example:
  python src/rank.py --data data/earbuds --date 2022-07-01 \
      --query "noise cancelling earbuds with long battery life" --preset full
"""
import argparse
import json

from temporal_features import TemporalFeatures
from temporal_search import AGGREGATORS, TemporalProductSearcher

PRESETS = ("bm25", "recency", "momentum", "full")


def weights_for(preset, beta, gamma):
    return {"bm25": (1.0, 0.0, 0.0), "recency": (1.0, beta, 0.0),
            "momentum": (1.0, 0.0, gamma), "full": (1.0, beta, gamma)}[preset]


class TimeAwareRanker:
    def __init__(self, data_dir, half_life_days=365, window_weeks=26, min_reviews=20):
        self.searcher = TemporalProductSearcher(data_dir)
        self.features = TemporalFeatures(data_dir, half_life_days, window_weeks, min_reviews)

    def candidates(self, query, ref_date, candidates=100, agg="padded_mean", **kw):
        """Top BM25 products with every signal attached (weights not applied yet)."""
        cands, mode = self.searcher.search(query, ref_date, top=candidates, agg=agg, **kw)
        if not cands:
            return [], mode
        hi = max(c["score"] for c in cands)
        lo = min(c["score"] for c in cands)
        for c in cands:
            f = self.features.features(c["parent_asin"], ref_date)
            c["bm25"] = c.pop("score")
            c["bm25_norm"] = (c["bm25"] - lo) / (hi - lo) if hi > lo else 1.0
            c["momentum_norm"] = (f["momentum"] + 1) / 2
            c.update(f)
        rh = max(c["rating_1y"] for c in cands)
        rl = min(c["rating_1y"] for c in cands)
        for c in cands:  # control signal for evaluate.py, min-max like BM25
            c["rating_norm"] = (c["rating_1y"] - rl) / (rh - rl) if rh > rl else 0.5
        return cands, mode

    def rank(self, query, ref_date, alpha=1.0, beta=0.2, gamma=0.3, top=10,
             candidates=100, agg="padded_mean", **kw):
        cands, mode = self.candidates(query, ref_date, candidates, agg, **kw)
        return fuse(cands, alpha, beta, gamma, top), mode


def fuse(cands, alpha, beta, gamma, top=10, delta=0.0):
    """Return ranked copies of the candidates using weighted BM25, recency, momentum, and rating."""
    scored = []
    for c in cands:
        c = dict(c)
        c["score"] = (alpha * c["bm25_norm"] + beta * c["recency"] + gamma * c["momentum_norm"]
                      + delta * c.get("rating_norm", 0.0))
        scored.append(c)
    scored.sort(key=lambda c: -c["score"])
    for i, c in enumerate(scored, 1):
        c["rank"] = i
    return scored[:top]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", required=True)
    ap.add_argument("--query", required=True)
    ap.add_argument("--date", required=True, help="reference date YYYY-MM-DD")
    ap.add_argument("--preset", choices=PRESETS, default="full")
    ap.add_argument("--beta", type=float, default=0.2, help="recency weight")
    ap.add_argument("--gamma", type=float, default=0.3, help="momentum weight")
    ap.add_argument("--top", type=int, default=10)
    ap.add_argument("--candidates", type=int, default=100, help="BM25 products to re-rank")
    ap.add_argument("--agg", choices=AGGREGATORS, default="padded_mean")
    ap.add_argument("--half-life", type=int, default=365, help="recency half-life in days")
    ap.add_argument("--window-weeks", type=int, default=26, help="momentum window")
    ap.add_argument("--min-reviews", type=int, default=20, help="cold-start threshold (reviews up to the reference date)")
    ap.add_argument("--no-snapshot", action="store_true")
    ap.add_argument("--json", action="store_true")
    args = ap.parse_args()

    a, b, g = weights_for(args.preset, args.beta, args.gamma)
    ranker = TimeAwareRanker(args.data, args.half_life, args.window_weeks, args.min_reviews)
    results, mode = ranker.rank(args.query, args.date, a, b, g, top=args.top,
                                candidates=args.candidates, agg=args.agg,
                                use_snapshot=not args.no_snapshot)
    if args.json:
        print(json.dumps({"mode": mode, "weights": [a, b, g], "results": results},
                         indent=2, ensure_ascii=False, default=str))
        return
    print(f'query="{args.query}"  reference_date={args.date}  mode={mode}  '
          f'preset={args.preset}  (alpha={a}, beta={b}, gamma={g})\n')
    print(" #  score  bm25n  recen  momen  (vol   sent)  win  title")
    for r in results:
        cold = "  cold" if r["cold_start"] else ""
        print(f"{r['rank']:2d}  {r['score']:.3f}  {r['bm25_norm']:.3f}  {r['recency']:.3f}  "
              f"{r['momentum']:+.2f}  ({r['volume_momentum']:+.2f} {r['sentiment_momentum']:+.2f})  "
              f"{r['window_reviews']:3d}  {r['title'][:55]}{cold}")


if __name__ == "__main__":
    main()
