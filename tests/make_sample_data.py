"""Generate Amazon-format review and metadata fixtures for the sample pipeline.

Stagger launch and decline dates to exercise reference-date search.
"""
import gzip
import json
import random
import sys
from datetime import datetime, timezone

random.seed(7)
out_dir = sys.argv[1] if len(sys.argv) > 1 else "data/raw_sample"

EARBUD_CATS = ["Electronics", "Headphones, Earbuds & Accessories", "Headphones & Earbuds", "Earbud Headphones"]
PRODUCTS = [
    # asin, title, launch, fade (date reviews taper off), strengths
    ("B0SONYXM4", "Sony WF-1000XM4 Noise Canceling Wireless Earbuds", "2021-06-15", "2023-09-30", ["anc", "battery"]),
    ("B0APPPRO1", "Apple AirPods Pro (1st Generation) Wireless Earbuds", "2019-10-30", "2022-10-01", ["anc", "fit"]),
    ("B0APPPRO2", "Apple AirPods Pro (2nd Generation) Wireless Earbuds", "2022-09-23", "2023-09-30", ["anc", "battery", "fit"]),
    ("B0JABRA75", "Jabra Elite 75t True Wireless Earbuds", "2020-01-01", "2022-06-01", ["battery", "calls"]),
    ("B0JABRA85", "Jabra Elite 85t Advanced Noise-Cancelling Earbuds", "2020-11-01", "2023-09-30", ["anc", "calls"]),
    ("B0ANKERP3", "Soundcore Anker Liberty 4 NC Wireless Earbuds", "2022-10-01", "2023-09-30", ["anc", "battery", "price"]),
    ("B0SKULL01", "Skullcandy Dime True Wireless Earbuds", "2020-06-01", "2023-09-30", ["price"]),
    ("B0BOSEQC1", "Bose QuietComfort Earbuds II", "2022-09-15", "2023-09-30", ["anc", "fit"]),
]
NON_EARBUD = [("B0CABLE01", "USB-C Charging Cable 6ft", ["Electronics", "Computers & Accessories", "Cables"]),
              ("B0SPEAK01", "Portable Bluetooth Speaker", ["Electronics", "Portable Audio & Video", "Speakers"])]

POS = {
    "anc": ["The noise cancelling is excellent, it blocks out the train and office chatter.",
            "Active noise cancellation is the best I have tried, planes are finally quiet."],
    "battery": ["Battery life is great, easily 8 hours of listening on a single charge.",
                "The battery lasts all day and the case gives several extra charges."],
    "fit": ["They fit comfortably for hours and stay in my ears while running.",
            "Very comfortable fit with the included ear tips."],
    "calls": ["Call quality is clear and people can hear me well even outside.",
              "Microphones are great for work calls."],
    "price": ["Great value for the price, cheap but they sound good.",
              "Budget earbuds that punch above their price."],
}
NEG = ["Battery life dropped a lot after a few months, now barely 3 hours.",
       "The noise cancelling is weak, I still hear everything around me.",
       "Connection keeps dropping and the left earbud disconnects.",
       "Uncomfortable after an hour, they hurt my ears.",
       "Stopped charging in the case after six months."]


def ms(d):
    return int(datetime.strptime(d, "%Y-%m-%d").replace(tzinfo=timezone.utc).timestamp() * 1000)


def main():
    import os
    os.makedirs(out_dir, exist_ok=True)
    with gzip.open(f"{out_dir}/meta_Electronics.jsonl.gz", "wt") as f:
        for asin, title, launch, *_ in PRODUCTS:
            listed = datetime.strptime(launch, "%Y-%m-%d").strftime("%B %d, %Y")
            f.write(json.dumps({"main_category": "All Electronics", "title": title, "average_rating": 4.3,
                                "rating_number": 5000, "features": [], "description": [], "price": None,
                                "images": [], "videos": [], "store": title.split()[0], "categories": EARBUD_CATS,
                                "details": {"Date First Available": listed}, "parent_asin": asin, "bought_together": None}) + "\n")
        for asin, title, cats in NON_EARBUD:
            f.write(json.dumps({"title": title, "rating_number": 5000, "categories": cats,
                                "parent_asin": asin}) + "\n")

    n = 0
    with gzip.open(f"{out_dir}/Electronics.jsonl.gz", "wt") as f:
        for asin, title, launch, fade, strengths in PRODUCTS:
            a, b = ms(launch), ms(fade)
            for _ in range(random.randint(160, 260)):
                # review volume ramps up after launch, then decays
                t = a + int((b - a) * random.betavariate(1.6, 2.4))
                good = random.random() < 0.75
                text = " ".join(random.sample(POS[random.choice(strengths)], 1) +
                                ([random.choice(NEG)] if not good else []) +
                                ["Overall I would recommend them." if good else "Disappointed overall."])
                if random.random() < 0.15:  # a few long reviews to exercise passage chunking
                    text = " ".join([text] * 12)
                f.write(json.dumps({"rating": 5.0 if good else 2.0, "title": "Great" if good else "Meh",
                                    "text": text, "images": [], "asin": asin, "parent_asin": asin,
                                    "user_id": f"U{n:06d}", "timestamp": t, "helpful_vote": 0,
                                    "verified_purchase": True}) + "\n")
                n += 1
        for asin, *_ in NON_EARBUD:
            for i in range(80):
                f.write(json.dumps({"rating": 4.0, "title": "ok", "text": "Works fine, battery charging is fast.",
                                    "asin": asin, "parent_asin": asin, "user_id": f"U{n:06d}",
                                    "timestamp": ms("2021-05-01") + i * 86_400_000,
                                    "helpful_vote": 0, "verified_purchase": True}) + "\n")
                n += 1
    print(f"wrote {n} reviews to {out_dir}")


if __name__ == "__main__":
    main()
