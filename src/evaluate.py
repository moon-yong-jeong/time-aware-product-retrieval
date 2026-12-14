"""
Ablation experiment: nDCG@10 of the time-aware ranker against the content-based
relevance proxy (judge.py), at several reference dates, plus the secondary analysis.

Primary (per reference date, mean over queries):
  bm25          relevance only
  +recency      bm25 + beta * recency
  +momentum     bm25 + gamma * momentum
  full          bm25 + beta * recency + gamma * momentum
  rating-only   candidates sorted by mean star rating of the past year (no time signal)
  bm25+rating   bm25 + delta * rating                     (non-temporal control)
  full+rating   bm25 + beta*rec + gamma*mom + delta*rating
Configs marked * have weights tuned on a DEV date (the first --dates entry) by grid
search, then applied unchanged to the other (TEST) dates. The rating controls answer
"is the gain about TIME, or just about pushing well-rated products up?": if
full+rating beats bm25+rating, recency / momentum add something rating does not.
Every comparison gets wins / losses per query and a p-value from a paired
randomization test; the TEST-pooled column combines all TEST-date queries.

Two relevance proxies (--proxy):
  past   : positive share of reviews in the year BEFORE D (what was known at D)
  future : positive share of reviews in the months AFTER D, for products that existed
           at D. No ranking signal sees these reviews, so this proxy cannot be
           circular with the rating control or with momentum.

Secondary: does momentum at date D anticipate later attention? Spearman correlation
between momentum at D and the product's category-relative review growth over the
13 weeks AFTER D vs the 13 weeks before. Future reviews are used here only as the
evaluation target, never as an input.

Writes per-query scores to eval/results/per_query.csv and the summary to
eval/results/summary.txt.

Example:
  python src/evaluate.py --data data/earbuds --dates 2022-01-01 2022-07-01 2023-01-01
"""
import argparse
import csv
import io
import math
import os
import random
import sys
from bisect import bisect_right

from judge import Judge, load_queries
from rank import TimeAwareRanker, fuse
from temporal_features import date_to_day

GRID = (0.0, 0.1, 0.2, 0.3, 0.5, 0.8, 1.2, 2.0, 3.0)


def ndcg(ranked_asins, qrels, k=10):
    dcg = sum((2 ** qrels.get(a, 0) - 1) / math.log2(i + 2) for i, a in enumerate(ranked_asins[:k]))
    ideal = sorted(qrels.values(), reverse=True)[:k]
    idcg = sum((2 ** g - 1) / math.log2(i + 2) for i, g in enumerate(ideal))
    return dcg / idcg if idcg else None  # None: query has no relevant product at this date


def spearman(xs, ys):
    def ranks(v):
        order = sorted(range(len(v)), key=v.__getitem__)
        r = [0.0] * len(v)
        i = 0
        while i < len(v):
            j = i
            while j + 1 < len(v) and v[order[j + 1]] == v[order[i]]:
                j += 1
            for t in range(i, j + 1):
                r[order[t]] = (i + j) / 2
            i = j + 1
        return r
    rx, ry = ranks(xs), ranks(ys)
    n = len(xs)
    mx, my = sum(rx) / n, sum(ry) / n
    cov = sum((a - mx) * (b - my) for a, b in zip(rx, ry))
    sx = math.sqrt(sum((a - mx) ** 2 for a in rx))
    sy = math.sqrt(sum((b - my) ** 2 for b in ry))
    return cov / (sx * sy) if sx and sy else 0.0


def future_growth(feats, ref_date, weeks=13, k=10):
    """Category-relative log growth of reviews in (D, D+w] vs (D-w, D], per product."""
    ref, span = date_to_day(ref_date), 7 * weeks

    def counts(days):
        a = bisect_right(days, ref - span)
        b = bisect_right(days, ref)
        c = bisect_right(days, ref + span)
        return b - a, c - b

    p0, p1 = counts(feats.cat_days)
    cat = math.log((p1 + k) / (p0 + k))
    return {asin: math.log((n1 + k) / (n0 + k)) - cat
            for asin, (n0, n1) in ((a, counts(ds)) for a, ds in feats.days.items())}


def mean(xs):
    xs = [x for x in xs if x is not None]
    return sum(xs) / len(xs) if xs else float("nan")


def randomization_test(xs, ys, n_perm=10000, seed=0):
    """Two-sided paired randomization (sign-flip) test on per-query differences.
    Standard for IR system comparison with few queries (Smucker et al., 2007)."""
    diffs = [x - y for x, y in zip(xs, ys)]
    if not diffs or all(abs(d) < 1e-12 for d in diffs):
        return 0.0, 1.0
    obs = abs(sum(diffs)) / len(diffs)
    rng = random.Random(seed)
    hits = 0
    for _ in range(n_perm):
        t = abs(sum(d if rng.random() < 0.5 else -d for d in diffs)) / len(diffs)
        hits += t >= obs - 1e-12
    return sum(diffs) / len(diffs), (hits + 1) / (n_perm + 1)


def evaluate_proxy(label, judge, ranker, queries, args, dev):
    """Runs every configuration against one relevance proxy; returns (report text, csv rows)."""
    pool = {}
    for d in args.dates:
        for q in queries:
            cands, _ = ranker.candidates(q["query"], d, candidates=args.candidates)
            pool[(d, q["qid"])] = (cands, judge.qrels(q["aspects"], d))
        print(f"  [{label}] {d}: candidates and judgments ready", file=sys.stderr)

    def run(d, a, b, g, r=0.0):
        out = {}
        for q in queries:
            cands, qrels = pool[(d, q["qid"])]
            out[q["qid"]] = ndcg([c["parent_asin"] for c in fuse(cands, a, b, g, delta=r)], qrels)
        return out

    def tune(space):
        """Best (alpha, beta, gamma, delta) on the DEV date; ties keep the first (simplest)."""
        return max(space, key=lambda w: mean(run(dev, *w).values()))

    # Weights are (alpha=BM25, beta=recency, gamma=momentum, delta=rating).
    # "*" configs are grid-searched on the DEV date only, then applied unchanged.
    G = GRID
    t_rec = tune([(1.0, b, 0.0, 0.0) for b in G])
    t_mom = tune([(1.0, 0.0, g, 0.0) for g in G])
    t_full = tune([(1.0, b, g, 0.0) for b in G for g in G])
    t_rat = tune([(1.0, 0.0, 0.0, r) for r in G])
    t_rrat = tune([(1.0, b, 0.0, r) for b in G for r in G])
    t_frat = tune([(1.0, b, g, r) for b in G for g in G for r in G])
    configs = [  # name, weights, compare-against
        ("bm25", (1.0, 0.0, 0.0, 0.0), None),
        ("+recency", (1.0, args.beta, 0.0, 0.0), "bm25"),
        ("+momentum", (1.0, 0.0, args.gamma, 0.0), "bm25"),
        ("full", (1.0, args.beta, args.gamma, 0.0), "bm25"),
        ("+recency*", t_rec, "bm25"),
        ("+momentum*", t_mom, "bm25"),
        ("full*", t_full, "+recency*"),
        ("rating-only", (0.0, 0.0, 0.0, 1.0), "bm25"),
        ("bm25+rating*", t_rat, "bm25"),
        ("rec+rating*", t_rrat, "bm25+rating*"),
        ("full+rating*", t_frat, "rec+rating*"),
    ]
    results = {(d, name): run(d, *w) for d in args.dates for name, w, _ in configs}
    tests = [d for d in args.dates if d != dev]

    def compare(name, ref, dates):
        xs, ys = [], []
        for d in dates:
            a, b = results[(d, name)], results[(d, ref)]
            for k in a:
                if a[k] is not None and b[k] is not None:
                    xs.append(a[k])
                    ys.append(b[k])
        win = sum(x > y + 1e-9 for x, y in zip(xs, ys))
        loss = sum(x < y - 1e-9 for x, y in zip(xs, ys))
        delta, pval = randomization_test(xs, ys)
        return win, len(xs) - win - loss, loss, delta, pval

    buf = io.StringIO()
    p = lambda *a: print(*a, file=buf)  # noqa: E731
    judged = {d: sum(1 for q in queries if pool[(d, q["qid"])][1]) for d in args.dates}
    p(f"=== {label} ===")
    p("queries with at least one relevant product: " + ", ".join(f"{d}: {judged[d]}" for d in args.dates))
    head = f"{'config':13s} {'a/b/g/d':16s} {'vs':13s}" + \
        "".join(f"  {d + (' DEV' if d == dev else ''):>16s}" for d in args.dates) + \
        f"   {'TEST pooled: delta  W/T/L    p':>34s}"
    p(head)
    rows = []
    for name, w, ref in configs:
        ws = "/".join(f"{x:g}" for x in w)
        line = f"{name:13s} {ws:16s} {(ref or '-'):13s}"
        for d in args.dates:
            res = results[(d, name)]
            line += f"  {mean(res.values()):7.4f}"
            if ref:
                wn, _, ls, _, pv = compare(name, ref, [d])
                line += f" {wn:2d}:{ls:<2d}{'*' if pv < 0.05 else ' '}"
            else:
                line += "         "
            for qid, v in res.items():
                rows.append([label, d, qid, name, *w, "" if v is None else f"{v:.4f}"])
        if ref:
            wn, ti, ls, dl, pv = compare(name, ref, tests)
            line += f"   {dl:+.4f}  {wn:2d}/{ti:2d}/{ls:2d}  {pv:.4f}"
        p(line)
    p(f"per-date cells: mean nDCG@10, then wins:losses vs 'vs' (* = p < 0.05, paired "
      f"randomization test, 10,000 sign flips). TEST pooled = all queries of {', '.join(tests)}.")
    p("")
    return buf.getvalue(), rows


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", required=True)
    ap.add_argument("--queries", default=os.path.join(os.path.dirname(__file__), "..", "eval", "queries.json"))
    ap.add_argument("--dates", nargs="+", default=["2022-01-01", "2022-07-01", "2023-01-01"],
                    help="reference dates; the first one is the DEV date used for tuning")
    ap.add_argument("--proxy", nargs="+", choices=["past", "future"], default=["past", "future"],
                    help="past: reviews in the year before D; future: reviews in the months after D")
    ap.add_argument("--future-days", type=int, default=182, help="future proxy window")
    ap.add_argument("--beta", type=float, default=0.2)
    ap.add_argument("--gamma", type=float, default=0.3)
    ap.add_argument("--candidates", type=int, default=100)
    ap.add_argument("--window-days", type=int, default=365, help="past proxy window")
    ap.add_argument("--out", default=os.path.join(os.path.dirname(__file__), "..", "eval", "results"))
    args = ap.parse_args()

    queries = load_queries(args.queries)
    ranker = TimeAwareRanker(args.data)
    dev = args.dates[0]

    buf = io.StringIO()
    print(f"nDCG@10 over {len(queries)} queries, candidates={args.candidates}. "
          f"* configs: weights grid-searched on {dev} (DEV) over {list(GRID)}, then applied "
          f"unchanged to the TEST dates.  a/b/g/d = weights of bm25 / recency / momentum / rating.",
          file=buf)
    print("", file=buf)
    all_rows = []
    for proxy in args.proxy:
        if proxy == "past":
            judge = Judge(args.data, window_days=args.window_days)
            label = f"PAST proxy (reviews in the {args.window_days} days before D)"
        else:
            judge = Judge(args.data, future_days=args.future_days)
            label = f"FUTURE proxy (reviews in the {args.future_days} days after D)"
        text, rows = evaluate_proxy(label, judge, ranker, queries, args, dev)
        buf.write(text)
        all_rows += rows

    # Secondary analysis
    feats = ranker.features
    print("Secondary: Spearman(momentum at D, category-relative review growth over the next 13 weeks)",
          file=buf)
    print(f"{'date':12s} {'products':>8s} {'momentum':>9s} {'volume':>8s} {'sentiment':>9s}", file=buf)
    for d in args.dates:
        growth = future_growth(feats, d)
        xs, vs, ss, ys = [], [], [], []
        for asin in feats.days:
            f = feats.features(asin, d)
            if f["cold_start"]:
                continue
            xs.append(f["momentum"])
            vs.append(f["volume_momentum"])
            ss.append(f["sentiment_momentum"])
            ys.append(growth[asin])
        print(f"{d:12s} {len(xs):8d} {spearman(xs, ys):9.3f} {spearman(vs, ys):8.3f} "
              f"{spearman(ss, ys):9.3f}", file=buf)
    print(buf.getvalue())

    os.makedirs(args.out, exist_ok=True)
    with open(os.path.join(args.out, "summary.txt"), "w") as f:
        f.write(buf.getvalue())
    with open(os.path.join(args.out, "per_query.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["proxy", "date", "qid", "config", "alpha", "beta", "gamma", "delta", "ndcg10"])
        w.writerows(all_rows)
    print(f"saved {args.out}/summary.txt and per_query.csv", file=sys.stderr)


if __name__ == "__main__":
    main()
