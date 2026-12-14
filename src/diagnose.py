"""
Why did momentum not help, and why did recency help?

Runs on features only (no retrieval), over monthly reference dates, and writes
eval/results/diagnosis.txt. Every product/date pair with enough history is a data
point; correlations are Spearman's rho.

  A. Recency hypothesis: is the positive share of a product's reviews lower the
     older the product is (complaints pile up)? Past year and next 6 months.
  B. Lifecycle: how does volume momentum depend on product age? If young products
     rise and old ones fall, momentum mostly re-encodes age, which recency already has.
  C. Overlap: rho(momentum, recency).
  D. Persistence: does volume momentum predict review growth over the next weeks,
     for windows of 8 / 13 / 26 / 52 weeks? Also within age buckets, to remove the
     lifecycle effect.
  E. Which signal anticipates FUTURE satisfaction (positive share over the next
     6 months)? momentum, its parts, a text-based sentiment trend, recency, rating.
  F. Merged listings: products whose reviews start long before Amazon's listing date
     (reviews carried over from another listing). Does excluding them change D?

Example:
  python src/diagnose.py --data data/earbuds
"""
import argparse
import csv
import os
from bisect import bisect_right
from collections import defaultdict

from evaluate import future_growth, spearman
from temporal_features import TemporalFeatures, date_to_day

AGE_BUCKETS = [(0, 182, "<6 months"), (182, 365, "6-12 months"), (365, 730, "1-2 years"),
               (730, 1095, "2-3 years"), (1095, 10 ** 6, ">3 years")]


def monthly(start, end):
    y, m = start
    out = []
    while (y, m) <= end:
        out.append(f"{y:04d}-{m:02d}-01")
        y, m = (y + 1, 1) if m == 12 else (y, m + 1)
    return out


def bucket(age):
    for lo, hi, name in AGE_BUCKETS:
        if lo <= age < hi:
            return name
    return AGE_BUCKETS[-1][2]


class Opinions:
    """All aspect mentions of a product pooled: positive share in any day window."""

    def __init__(self, data_dir):
        days, pols = defaultdict(list), defaultdict(list)
        with open(os.path.join(data_dir, "aspect_mentions.csv"), newline="") as f:
            for r in csv.DictReader(f):
                days[r["parent_asin"]].append(int(r["day"]))
                pols[r["parent_asin"]].append(int(r["polarity"]) > 0)
        self.days, self.cum = {}, {}
        for a, ds in days.items():
            order = sorted(range(len(ds)), key=ds.__getitem__)
            self.days[a] = [ds[i] for i in order]
            cum, c = [0], 0
            for i in order:
                c += pols[a][i]
                cum.append(c)
            self.cum[a] = cum

    def share(self, asin, lo_day, hi_day, min_n=20):
        """Positive share of mentions with lo_day < day <= hi_day (None if too few)."""
        ds = self.days.get(asin)
        if not ds:
            return None
        i, j = bisect_right(ds, lo_day), bisect_right(ds, hi_day)
        if j - i < min_n:
            return None
        return (self.cum[asin][j] - self.cum[asin][i] + 1) / (j - i + 2)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", required=True)
    ap.add_argument("--first", default="2021-01", help="first monthly reference date (YYYY-MM)")
    ap.add_argument("--last", default="2023-03", help="last one; must leave 6 months of data after it")
    ap.add_argument("--out", default=os.path.join(os.path.dirname(__file__), "..", "eval", "results"))
    args = ap.parse_args()
    y0, m0 = map(int, args.first.split("-"))
    y1, m1 = map(int, args.last.split("-"))
    dates = monthly((y0, m0), (y1, m1))

    lines = []
    p = lines.append
    feats = TemporalFeatures(args.data)
    ops = Opinions(args.data)
    p(f"Momentum / recency diagnosis over {len(dates)} monthly reference dates "
      f"({dates[0]} .. {dates[-1]}), {len(feats.days):,} products.\n")

    # one record per (product, date) with enough history
    recs = []
    for d in dates:
        ref = date_to_day(d)
        growth = future_growth(feats, d, weeks=13)
        for asin in feats.days:
            f = feats.features(asin, d)
            if f["cold_start"]:
                continue
            recs.append({
                "date": d, "asin": asin, "age": ref - f["launch_day"],
                "recency": f["recency"], "momentum": f["momentum"],
                "vol": f["volume_momentum"], "sent": f["sentiment_momentum"],
                "rating": f["rating_1y"], "growth": growth[asin],
                "share_past": ops.share(asin, ref - 365, ref),
                "share_future": ops.share(asin, ref, ref + 182),
                "share_recent": ops.share(asin, ref - 91, ref, min_n=10),
                "share_earlier": ops.share(asin, ref - 182, ref - 91, min_n=10),
            })
    p(f"product/date pairs with enough history: {len(recs):,}\n")

    # A. recency hypothesis
    p("A. Positive share of review opinions by product age")
    p(f"   {'age at D':12s} {'pairs':>7s} {'past year':>10s} {'next 6 months':>14s}")
    by = defaultdict(list)
    for r in recs:
        by[bucket(r["age"])].append(r)
    for _, _, name in AGE_BUCKETS:
        rs = by.get(name, [])
        sp = [r["share_past"] for r in rs if r["share_past"] is not None]
        sf = [r["share_future"] for r in rs if r["share_future"] is not None]
        if rs:
            fmt = lambda xs, w: f"{sum(xs) / len(xs):{w}.3f}" if xs else f"{'-':>{w}s}"  # noqa: E731
            p(f"   {name:12s} {len(rs):7,d} {fmt(sp, 10)} {fmt(sf, 14)}")
    xy = [(r["age"], r["share_future"]) for r in recs if r["share_future"] is not None]
    p(f"   rho(age, future positive share) = {spearman(*zip(*xy)):+.3f}  (negative = older products "
      "disappoint more)\n")

    # B. lifecycle
    p("B. Volume momentum by product age (lifecycle)")
    for _, _, name in AGE_BUCKETS:
        rs = by.get(name, [])
        if rs:
            v = sorted(r["vol"] for r in rs)
            p(f"   {name:12s} mean {sum(v) / len(v):+.3f}   median {v[len(v) // 2]:+.3f}   "
              f"share rising {sum(x > 0 for x in v) / len(v):.0%}")
    p("")

    # C. overlap
    p("C. Overlap between signals (rho over all pairs)")
    for a, b in (("momentum", "recency"), ("vol", "recency"), ("sent", "recency"),
                 ("momentum", "rating"), ("recency", "rating")):
        p(f"   rho({a}, {b}) = {spearman([r[a] for r in recs], [r[b] for r in recs]):+.3f}")
    p("")

    # D. persistence by window
    p("D. Does volume momentum persist? rho(volume momentum over W weeks, category-relative "
      "growth over the next W/2 weeks)")
    for w in (8, 13, 26, 52):
        fw = TemporalFeatures(args.data, window_weeks=w)
        xs, ys = [], []
        for d in dates:
            g = future_growth(fw, d, weeks=max(1, w // 2))
            for asin in fw.days:
                f = fw.features(asin, d)
                if not f["cold_start"]:
                    xs.append(f["volume_momentum"])
                    ys.append(g[asin])
        p(f"   W = {w:2d} weeks: rho = {spearman(xs, ys):+.3f}   ({len(xs):,} pairs)")
    p("   within age buckets (W = 26), i.e. with the lifecycle effect held fixed:")
    for _, _, name in AGE_BUCKETS:
        rs = by.get(name, [])
        if len(rs) > 30:
            p(f"   {name:12s} rho = {spearman([r['vol'] for r in rs], [r['growth'] for r in rs]):+.3f}"
              f"   ({len(rs):,} pairs)")
    p("")

    # E. future satisfaction
    p("E. Which signal at D anticipates the positive share of the NEXT 6 months?")
    fut = [r for r in recs if r["share_future"] is not None]
    for r in fut:  # text-based sentiment trend: opinion share last 13 weeks minus the 13 before
        r["text_trend"] = (r["share_recent"] - r["share_earlier"]
                           if r["share_recent"] is not None and r["share_earlier"] is not None else 0.0)
    for key, desc in (("momentum", "momentum (volume + star trend)"), ("vol", "volume momentum"),
                      ("sent", "star-rating trend"), ("text_trend", "text-sentiment trend"),
                      ("recency", "recency"), ("rating", "mean rating, past year"),
                      ("share_past", "positive share, past year")):
        pairs = [(r[key], r["share_future"]) for r in fut if r[key] is not None]
        p(f"   {desc:32s} rho = {spearman(*zip(*pairs)):+.3f}")
    p("")

    # F. merged listings
    merged = {a for a, ds in feats.days.items()
              if a in feats.listed and ds and ds[0] < feats.listed[a] - 180}
    p(f"F. Products whose first review is >180 days before Amazon's listing date "
      f"(likely reviews carried over from another listing): {len(merged):,} of {len(feats.days):,}")
    keep = [r for r in recs if r["asin"] not in merged]
    p(f"   rho(volume momentum, next-13-week growth): all {spearman([r['vol'] for r in recs], [r['growth'] for r in recs]):+.3f}"
      f"   without them {spearman([r['vol'] for r in keep], [r['growth'] for r in keep]):+.3f}")

    text = "\n".join(lines)
    print(text)
    os.makedirs(args.out, exist_ok=True)
    with open(os.path.join(args.out, "diagnosis.txt"), "w") as f:
        f.write(text + "\n")


if __name__ == "__main__":
    main()
