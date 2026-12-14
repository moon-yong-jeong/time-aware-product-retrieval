"""Leakage checks: no result may use a passage dated after the reference date,
and products launched after the date must not appear. Run after run_sample.sh."""
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
from prepare_corpus import to_ms  # noqa: E402
from temporal_search import TemporalProductSearcher  # noqa: E402
from temporal_features import TemporalFeatures, date_to_day  # noqa: E402
from rank import TimeAwareRanker  # noqa: E402

DATA = os.path.join(os.path.dirname(__file__), "..", "data", "sample")
LAUNCH = {"B0SONYXM4": "2021-06-15", "B0APPPRO2": "2022-09-23",
          "B0ANKERP3": "2022-10-01", "B0BOSEQC1": "2022-09-15"}
QUERIES = ["noise cancelling earbuds", "long battery life", "comfortable fit for running",
           "clear call quality", "cheap budget earbuds"]


def main():
    tps = TemporalProductSearcher(DATA)
    checks = 0
    for date in ["2021-01-01", "2022-07-01", "2023-06-30", "2022-01-15"]:
        cutoff = to_ms(date, end_of_day=True)
        for use_snap in (True, False):
            for q in QUERIES:
                passages, _ = tps.search_passages(q, date, use_snapshot=use_snap)
                assert all(d["timestamp_ms"] <= cutoff for _, d in passages), (q, date, "future passage")
                results, _ = tps.search(q, date, top=50, use_snapshot=use_snap)
                for r in results:
                    launch = LAUNCH.get(r["parent_asin"])
                    assert launch is None or launch <= date, (q, date, r["parent_asin"], "pre-launch product")
                    assert r["best_passage_date"] <= date
                checks += 1
    print(f"OK: {checks} query/date/mode combinations, no temporal leakage")

    # Temporal features must not change if every review after the reference date is deleted.
    feats = TemporalFeatures(DATA)
    n_feat = 0
    for date in ["2021-01-01", "2022-07-01", "2023-06-30", "2022-01-15"]:
        ref = date_to_day(date)
        past = TemporalFeatures.__new__(TemporalFeatures)
        past.__dict__.update(feats.__dict__)
        past.days = {a: [d for d in ds if d <= ref] for a, ds in feats.days.items()}
        past.ratings = {a: feats.ratings[a][:len(past.days[a])] for a in feats.days}
        past._build_category()  # category baseline from past reviews only, too
        for asin in feats.days:
            assert feats.features(asin, date) == past.features(asin, date), (asin, date)
            n_feat += 1
    print(f"OK: {n_feat} product/date feature checks, features use only past reviews")

    # Fused ranking: still no pre-launch products, and all signals are finite.
    ranker = TimeAwareRanker(DATA)
    for date in ["2021-01-01", "2022-07-01", "2023-06-30"]:
        for q in QUERIES:
            for r in ranker.rank(q, date, top=50)[0]:
                launch = LAUNCH.get(r["parent_asin"])
                assert launch is None or launch <= date, (q, date, r["parent_asin"])
                assert 0 <= r["recency"] <= 1 and -1 <= r["momentum"] <= 1
    print("OK: fused ranking checks passed")


if __name__ == "__main__":
    main()
