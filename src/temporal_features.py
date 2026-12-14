"""Compute product features from review_timeline.csv and products.jsonl.

Reviews are cut off at the reference date. Recency decays by half each
half_life_days, measured from the earlier of the listing date and the first
review. The listing date helps distinguish products that predate the corpus.

Momentum averages volume and rating changes across the two halves of the
review window. Volume uses tanh of the product's smoothed log count ratio
minus the category's ratio (default pseudocount: 10). Rating uses the change
in mean stars minus the category change, divided by the four-star range.
Each half's product mean is shrunk toward the category mean (default weight:
10). Products below min_reviews get neutral momentum and a cold-start flag.
Products with enough history and no reviews in the window get volume
momentum of -1.

The rating control averages stars over the past year, with shrinkage toward
the category mean.
"""
import csv
import json
import math
import os
from bisect import bisect_right
from collections import defaultdict
from datetime import datetime, timezone

DAY_MS = 86_400_000


def _day(ts_ms):
    return int(ts_ms) // DAY_MS


def date_to_day(date_str):
    dt = datetime.strptime(date_str, "%Y-%m-%d").replace(tzinfo=timezone.utc)
    return int(dt.timestamp() * 1000) // DAY_MS


def _halves(days, ratings, start, mid, end_day):
    """Counts and rating sums in [start, mid) and [mid, end_day] for sorted `days`."""
    a = bisect_right(days, start - 1)
    b = bisect_right(days, mid - 1)
    c = bisect_right(days, end_day)
    return b - a, c - b, sum(ratings[a:b]), sum(ratings[b:c])


class TemporalFeatures:
    def __init__(self, data_dir, half_life_days=365, window_weeks=26, min_reviews=20,
                 pseudo_count=10, rating_prior_weight=10):
        self.half_life_days = half_life_days
        self.window_weeks = window_weeks
        self.min_reviews = min_reviews
        self.k = pseudo_count
        self.m = rating_prior_weight

        days, ratings = defaultdict(list), defaultdict(list)
        with open(os.path.join(data_dir, "review_timeline.csv"), newline="") as f:
            for row in csv.DictReader(f):
                days[row["parent_asin"]].append(_day(row["timestamp_ms"]))
                ratings[row["parent_asin"]].append(float(row["rating"] or 0))
        # per product: review days sorted, ratings in the same order
        self.days, self.ratings = {}, {}
        for asin, ds in days.items():
            order = sorted(range(len(ds)), key=ds.__getitem__)
            self.days[asin] = [ds[i] for i in order]
            self.ratings[asin] = [ratings[asin][i] for i in order]
        self.cum_r = {a: self._cumsum(r) for a, r in self.ratings.items()}
        self._build_category()

        self.listed = {}  # asin -> day of "Date First Available"
        path = os.path.join(data_dir, "products.jsonl")
        if os.path.exists(path):
            with open(path, encoding="utf-8") as f:
                for line in f:
                    p = json.loads(line)
                    if p.get("date_first_available"):
                        self.listed[p["parent_asin"]] = date_to_day(p["date_first_available"])

    @staticmethod
    def _cumsum(xs):
        out, c = [0.0], 0.0
        for x in xs:
            c += x
            out.append(c)
        return out

    def _build_category(self):
        """Pool every product's reviews: the category baseline for relative momentum."""
        pairs = sorted((d, r) for a in self.days for d, r in zip(self.days[a], self.ratings[a]))
        self.cat_days = [d for d, _ in pairs]
        self.cat_ratings = [r for _, r in pairs]
        self.cat_cum_r = self._cumsum(self.cat_ratings)
        self._cat_cache = {}

    def _category_rating(self, ref, days=365):
        a = bisect_right(self.cat_days, ref - days)
        b = bisect_right(self.cat_days, ref)
        return (self.cat_cum_r[b] - self.cat_cum_r[a]) / (b - a) if b > a else 0.0

    def _window(self, ref):
        start = ref - 7 * self.window_weeks + 1
        mid = start + 7 * (self.window_weeks // 2)
        return start, mid

    def _category(self, ref):
        if ref not in self._cat_cache:
            start, mid = self._window(ref)
            n0, n1, s0, s1 = _halves(self.cat_days, self.cat_ratings, start, mid, ref)
            self._cat_cache[ref] = {"log_ratio": math.log((n1 + self.k) / (n0 + self.k)),
                                    "mean0": s0 / n0 if n0 else 0.0,
                                    "mean1": s1 / n1 if n1 else 0.0}
        return self._cat_cache[ref]

    def features(self, asin, ref_date):
        ref = date_to_day(ref_date)
        ds = self.days.get(asin, [])
        end = bisect_right(ds, ref)  # reviews on/before the reference date only
        out = {"n_reviews": end, "recency": 0.0, "volume_momentum": 0.0,
               "sentiment_momentum": 0.0, "momentum": 0.0, "cold_start": True,
               "window_reviews": 0, "launch_day": None, "rating_1y": 0.0}
        if end == 0:
            return out

        lo1 = bisect_right(ds, ref - 365)
        cum = self.cum_r[asin]
        out["rating_1y"] = ((cum[end] - cum[lo1]) + self.m * self._category_rating(ref)) / \
            ((end - lo1) + self.m)

        launch = min(ds[0], self.listed.get(asin, ds[0]))
        out["launch_day"] = launch
        out["recency"] = 0.5 ** (max(0, ref - launch) / self.half_life_days)

        start, mid = self._window(ref)
        n0, n1, s0, s1 = _halves(ds, self.ratings[asin], start, mid, ref)
        out["window_reviews"] = n0 + n1
        if end < self.min_reviews:  # genuinely new product: too little history to judge
            return out

        cat = self._category(ref)
        if n0 + n1 == 0:  # has history but nobody reviewed it in the window: fading out
            vol = -1.0
        else:
            vol = math.tanh(math.log((n1 + self.k) / (n0 + self.k)) - cat["log_ratio"])

        m = self.m
        p0 = (s0 + m * cat["mean0"]) / (n0 + m)
        p1 = (s1 + m * cat["mean1"]) / (n1 + m)
        sent = max(-1.0, min(1.0, ((p1 - p0) - (cat["mean1"] - cat["mean0"])) / 4))

        out.update(volume_momentum=vol, sentiment_momentum=sent,
                   momentum=0.5 * vol + 0.5 * sent, cold_start=False)
        return out
