"""
Content-based relevance proxy ("judgments") for a query at a reference date.

PAST proxy (default). A product is relevant to a query at date D when reviews written in the year before D
speak POSITIVELY about every attribute (aspect) the query asks for. For each aspect:

    share = (positive reviews + 1) / (reviews mentioning the aspect + 2)
            over reviews dated in (D - window_days, D]

Grades are RELATIVE to the other products for that aspect at that date (default):
among products with at least `min_support` mentions, a share at or above the 90th
percentile is grade 3, the 70th grade 2, the 40th grade 1, anything lower 0, and a
product with fewer mentions is 0. Aspects differ a lot in base rate (88 % of sound
mentions are positive, under 60 % for mics), so fixed cut-offs would make some
aspects nearly all "relevant" and others nearly empty. --absolute switches to fixed
cut-offs (share >= 0.90 / 0.80 / 0.65).

The product's grade for the query is the MINIMUM over the query's aspects (a product
has to deliver on all of them). The grade depends on the share of positive opinions,
not on how many reviews or mentions a product has, so it does not reward the review
volume that the momentum feature measures.

FUTURE proxy (future_days > 0, evaluate.py --proxy future): the same grading, but
from reviews written in the months AFTER D, for products that existed at D. It asks
"did the products ranked at D turn out well for the people who bought them next?",
and it shares no reviews with any ranking signal (all signals use reviews <= D).

Uses <data>/aspect_mentions.csv from extract_aspects.py.

Commands:
  python src/judge.py --data data/earbuds --date 2022-07-01          # grade overview
  python src/judge.py --data data/earbuds --export-check eval/proxy_check.csv --n 150
  python src/judge.py --data data/earbuds --score-check eval/proxy_check.csv
The last two validate the clause labels by hand: fill the human_label column with
1 / -1 / 0 (positive / negative / neutral or not about the aspect), then score it.
"""
import argparse
import csv
import json
import os
import random
from bisect import bisect_right
from collections import Counter, defaultdict

from temporal_features import date_to_day

THRESHOLDS = (0.90, 0.80, 0.65)  # absolute mode: share needed for grade 3 / 2 / 1
PERCENTILES = (90, 70, 40)        # relative mode: percentile needed for grade 3 / 2 / 1


class Judge:
    def __init__(self, data_dir, window_days=365, min_support=5, thresholds=THRESHOLDS,
                 relative=True, percentiles=PERCENTILES, future_days=0):
        """future_days > 0 switches to the FUTURE proxy: judge from reviews written in
        (D, D + future_days] instead of the year before D, and only for products that
        already existed at D (the only ones a system could have ranked then)."""
        self.window_days = window_days
        self.future_days = future_days
        self.min_support = min_support
        self.thresholds = thresholds
        self.relative = relative
        self.percentiles = percentiles
        self._cutoffs = {}
        days, pols = defaultdict(list), defaultdict(list)
        with open(os.path.join(data_dir, "aspect_mentions.csv"), newline="") as f:
            for r in csv.DictReader(f):
                key = (r["parent_asin"], r["aspect"])
                days[key].append(int(r["day"]))
                pols[key].append(int(r["polarity"]))
        self.days, self.cum_pos = {}, {}
        for key, ds in days.items():
            order = sorted(range(len(ds)), key=ds.__getitem__)
            self.days[key] = [ds[i] for i in order]
            cum, c = [0], 0
            for i in order:  # prefix sums of positives -> O(log n) window counts
                c += pols[key][i] > 0
                cum.append(c)
            self.cum_pos[key] = cum
        self.products = sorted({a for a, _ in self.days})
        self.first_day = {}
        for (a, _), ds in self.days.items():
            self.first_day[a] = min(self.first_day.get(a, ds[0]), ds[0])

    def existing(self, ref_day):
        if not self.future_days:
            return self.products
        return [a for a in self.products if self.first_day[a] <= ref_day]

    def aspect_stats(self, asin, aspect, ref_day):
        ds = self.days.get((asin, aspect))
        if not ds:
            return 0, 0
        if self.future_days:
            lo, hi = bisect_right(ds, ref_day), bisect_right(ds, ref_day + self.future_days)
        else:
            lo, hi = bisect_right(ds, ref_day - self.window_days), bisect_right(ds, ref_day)
        cum = self.cum_pos[(asin, aspect)]
        return cum[hi] - cum[lo], hi - lo  # positives, mentions

    def share(self, asin, aspect, ref_day):
        pos, n = self.aspect_stats(asin, aspect, ref_day)
        return None if n < self.min_support else (pos + 1) / (n + 2)

    def cutoffs(self, aspect, ref_day):
        """Share needed for grade 3 / 2 / 1 for this aspect at this date."""
        if not self.relative:
            return self.thresholds
        key = (aspect, ref_day)
        if key not in self._cutoffs:
            shares = sorted(x for x in (self.share(a, aspect, ref_day) for a in self.existing(ref_day))
                            if x is not None)
            if not shares:
                self._cutoffs[key] = (2.0, 2.0, 2.0)  # nothing can be relevant
            else:
                self._cutoffs[key] = tuple(shares[min(len(shares) - 1, int(len(shares) * p / 100))]
                                           for p in self.percentiles)
        return self._cutoffs[key]

    def aspect_grade(self, asin, aspect, ref_day):
        share = self.share(asin, aspect, ref_day)
        if share is None:
            return 0
        for g, t in zip((3, 2, 1), self.cutoffs(aspect, ref_day)):
            if share >= t:
                return g
        return 0

    def qrels(self, aspects, ref_date):
        """{parent_asin: grade} for every product with grade > 0."""
        ref = date_to_day(ref_date)
        out = {}
        for asin in self.existing(ref):
            g = min(self.aspect_grade(asin, a, ref) for a in aspects)
            if g:
                out[asin] = g
        return out


def load_queries(path):
    with open(path, encoding="utf-8") as f:
        return json.load(f)


# Hand validation of the clause labels
def export_check(data_dir, out_path, n, seed=13):
    from aspects import ASPECT_RE, CLAUSE_SPLIT, clause_score, label
    rng = random.Random(seed)
    with open(os.path.join(data_dir, "corpus", "docs.jsonl"), encoding="utf-8") as f:
        lines = f.readlines()
    buckets = {1: [], -1: [], 0: []}
    per_bucket = n // 3 + 1
    seen = set()
    for line in rng.sample(lines, min(len(lines), 40_000)):
        d = json.loads(line)
        for clause in CLAUSE_SPLIT.split(d["contents"]):
            low = clause.lower().strip()
            hits = [a for a, rx in ASPECT_RE.items() if rx.search(low)]
            if len(low) < 8 or not hits:
                continue
            if low in seen:
                continue
            seen.add(low)
            lab = label(clause_score(clause))
            if len(buckets[lab]) < per_bucket:
                buckets[lab].append((rng.choice(hits), clause.strip(), lab))
        if all(len(b) >= per_bucket for b in buckets.values()):
            break
    rows = [r for b in buckets.values() for r in b][:n]
    rng.shuffle(rows)
    os.makedirs(os.path.dirname(out_path) or ".", exist_ok=True)
    # Store the automatic labels separately so the manual check stays blind.
    with open(out_path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["id", "aspect", "clause", "human_label"])
        for i, (a, c, _) in enumerate(rows, 1):
            w.writerow([i, a, c, ""])
    with open(key_path(out_path), "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["id", "auto_label"])
        for i, (_, _, lab) in enumerate(rows, 1):
            w.writerow([i, lab])
    print(f"wrote {len(rows)} clauses to {out_path} (automatic labels hidden in "
          f"{key_path(out_path)}). Fill human_label with 1 / -1 / 0, judging only the "
          "sentiment toward the aspect column, or label them in the app's Validation tab.")


def key_path(path):
    root, ext = os.path.splitext(path)
    return f"{root}.key{ext or '.csv'}"


def score_check(path, quiet=False):
    """Compare human labels with the hidden automatic ones. Returns a stats dict."""
    with open(key_path(path), newline="", encoding="utf-8") as f:
        auto = {r["id"]: int(r["auto_label"]) for r in csv.DictReader(f)}
    pairs = []
    with open(path, newline="", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            if (r.get("human_label") or "").strip():
                pairs.append((auto[r["id"]], int(float(r["human_label"]))))
    if not pairs:
        print("no human labels filled in yet")
        return None
    n = len(pairs)
    acc = sum(a == h for a, h in pairs) / n
    ca, ch = Counter(a for a, _ in pairs), Counter(h for _, h in pairs)
    pe = sum(ca[k] * ch[k] for k in (1, -1, 0)) / (n * n)
    kappa = (acc - pe) / (1 - pe) if pe < 1 else 1.0
    stats = {"n": n, "accuracy": acc, "kappa": kappa, "classes": {}}
    lines = [f"labelled clauses: {n}   accuracy: {acc:.1%}   Cohen's kappa: {kappa:.2f}"]
    for k, name in ((1, "positive"), (-1, "negative"), (0, "neutral")):
        tp = sum(a == h == k for a, h in pairs)
        prec = tp / ca[k] if ca[k] else 0
        rec = tp / ch[k] if ch[k] else 0
        stats["classes"][name] = (prec, rec, ca[k], ch[k])
        lines.append(f"  {name:8s} precision {prec:.1%}  recall {rec:.1%}  (auto {ca[k]}, human {ch[k]})")
    # Measure polarity agreement when both labels are non-neutral.
    flips = sum(1 for a, h in pairs if a and h and a != h)
    stats["sign_errors"] = flips
    lines.append(f"  sign errors (auto +1 vs human -1 or the reverse): {flips}")
    stats["report"] = "\n".join(lines)
    if not quiet:
        print(stats["report"])
    return stats


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", required=True)
    ap.add_argument("--queries", default=os.path.join(os.path.dirname(__file__), "..", "eval", "queries.json"))
    ap.add_argument("--date", default="2022-07-01")
    ap.add_argument("--window-days", type=int, default=365)
    ap.add_argument("--min-support", type=int, default=5)
    ap.add_argument("--absolute", action="store_true", help="fixed share cut-offs instead of percentiles")
    ap.add_argument("--export-check", metavar="CSV")
    ap.add_argument("--n", type=int, default=150)
    ap.add_argument("--score-check", metavar="CSV")
    args = ap.parse_args()

    if args.export_check:
        export_check(args.data, args.export_check, args.n)
        return
    if args.score_check:
        score_check(args.score_check)
        return

    judge = Judge(args.data, args.window_days, args.min_support, relative=not args.absolute)
    print(f"reference date {args.date}: graded products per query (grade 3 / 2 / 1)")
    for q in load_queries(args.queries):
        qr = judge.qrels(q["aspects"], args.date)
        c = Counter(qr.values())
        print(f"  {q['qid']}  {c[3]:4d} {c[2]:4d} {c[1]:4d}   {q['query']}  {q['aspects']}")


if __name__ == "__main__":
    main()
