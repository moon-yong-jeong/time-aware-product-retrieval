# Time-Aware Product Retrieval

CS410 Text Information Systems, Fall 2026 final project (solo).

## Project Overview

I built a search engine over Amazon earbud reviews to see whether the date of a
search should affect how products rank. A query like "noise cancelling earbuds
with long battery life" could have different answers in 2021 and 2023 as new
models become available and more reviews accumulate for existing products.

The search engine retrieves products using BM25 and reranks them with signals
computed from reviews available by a chosen reference date. Recency measures
how new a product is. Momentum measures how its review volume and average star
rating have changed relative to the rest of the category. I also tested past
star ratings as a baseline.

My proposal asked whether review momentum could improve product ranking. On
the two held-out dates, using reviews from the following six months as a
relevance proxy, adding recency to BM25 improved nDCG@10 by 0.122 and improved
34 of 40 query/date pairs. The gains from adding temporal signals were smaller
once past star ratings were included. Adding momentum to BM25 helped on its
own, but adding it to BM25 with recency did not improve the score. The
diagnostic results suggest that momentum partly captures how new a product is
and that increases in review volume tend to reverse for older products.

## Setup and Usage

### Quick Start with Sample Data

You need Python 3.10-3.12 and Java 21 (Pyserini needs Java). I used conda on a MacBook
Air (M2).

```bash
conda create -n tapr python=3.11 -y
conda activate tapr
conda install -c conda-forge openjdk=21 -y
pip install -r requirements.txt

python run_sample.py      # builds everything on a small fake dataset, about 1-2 min
streamlit run app.py      # opens the web demo at http://localhost:8501
```

`run_sample.py` makes a synthetic dataset in the same format as the real Amazon files,
then builds the corpus and indexes, runs my leakage tests, does a search, and runs the
evaluation. If it prints `OK: ... no temporal leakage` and ends with `Sample pipeline OK`,
the sample pipeline has passed its checks. The scores from this synthetic dataset
are only for testing the pipeline.

In my setup, importing Pyserini 1.x tried to initialize an OpenAI client and failed
without an API key. The project scripts set a dummy `OPENAI_API_KEY` to work around
that import error.

### Windows

For Windows, the setup uses WSL2 to avoid native Java and Pyserini
dependency issues. In PowerShell as administrator, run `wsl --install -d Ubuntu`, restart, open
Ubuntu, install Miniforge, and follow the steps above. The Streamlit link still opens in
your normal Windows browser. I haven't tested this on a Windows machine myself.

### Full Dataset

The data is the Electronics category of Amazon Reviews 2023 from the McAuley Lab
(https://amazon-reviews-2023.github.io/):

- https://mcauleylab.ucsd.edu/public_datasets/data/amazon_2023/raw/review_categories/Electronics.jsonl.gz
- https://mcauleylab.ucsd.edu/public_datasets/data/amazon_2023/raw/meta_categories/meta_Electronics.jsonl.gz

The review file is about 22 GB unzipped. Both .gz and unzipped files work. I kept them one
folder above the code, so the commands use `../`:

```bash
# 1. build the corpus (about 3 min on my laptop)
python src/prepare_corpus.py --reviews ../Electronics.jsonl --meta ../meta_Electronics.jsonl \
    --out data/earbuds --category-keyword "earbud headphones" \
    --start 2020-01-01 --end 2023-09-30 --min-rating-number 300 --min-reviews 50

# 2. build the indexes (about 1.5 min)
python src/build_index.py --data data/earbuds --snapshots 2022-01-01 2022-07-01 2023-01-01 --threads 8

# 3. try a search from the command line
python src/rank.py --data data/earbuds --date 2022-07-01 --query "noise cancelling earbuds" --preset full

# 4. evaluation (each step takes a minute or a few)
python src/extract_aspects.py --data data/earbuds
python src/judge.py --data data/earbuds --date 2022-07-01
python src/evaluate.py --data data/earbuds --dates 2022-01-01 2022-07-01 2023-01-01
python src/diagnose.py --data data/earbuds

# 5. web demo
streamlit run app.py
```

This gives 2,070 earbud products, 935,430 reviews and 944,659 passages.

A note on the category filter: my first try used `earbud`, which also matched the parent
category "Headphones, Earbuds & Accessories", and half of my "earbuds" turned out to be
cases, ear pads and adapters. I switched to `"earbud headphones"` to narrow the match to the earbud category.

### Using the Web Demo

- In the sidebar, move the reference date slider. Search applies the selected date as a cutoff for reviews. You can also pick a weighting preset. The default is the combination that
  did best in my evaluation; "Custom" lets you set the weights yourself.
- Search tab: type a query and hit Search (or pick an example). The table shows every
  signal for each product. If you expand a product you get the review passage that
  matched best, how positive people were about the things in your query over the past
  year, and a weekly review chart with the reference date marked in red. The "show what
  happened after" checkbox greys in the later reviews, just for hindsight. It doesn't
  change the ranking.
- Compare dates tab: same query at two dates side by side. I found this the easiest way
  to see the time effect.
- Evaluation Tool: Validation tab: this one isn't part of the search. I used it to
  hand-check the automatic sentiment labels that my evaluation depends on (see below).

## Implementation

### Corpus

`prepare_corpus.py` streams the two raw files line by line (the review file is too large
to load into memory at once). It keeps earbud products with at least 300 ratings overall and at least 50
reviews between 2020-01 and 2023-09. Each review is cut into passages of up to 120 words
on sentence boundaries, and each passage keeps its product id and date. It also writes a
small timeline file (date and star rating per review), which the time signals use.

At first I put the product title in front of every passage so that words like "earbuds"
would match. Amazon titles often contain query terms ("Noise Cancelling ... Long Battery
Life ..."). Repeating a title on every passage let those terms dominate the
ranking even when the review itself did not discuss them. Now only the review title and text
are searched. I also drop the review title when it just repeats the first sentence,
which happens a lot and was double counting words.

### Temporal Cutoffs and Snapshot Indexes

I built a full index and a separate snapshot index for each evaluation date.
The snapshots contain passages dated on or before the reference date, so BM25
computes IDF and average document length from those passages. The ranking
features also use review histories cut off at the reference date.
`tests/test_temporal.py` checks that results exclude later reviews and products
unavailable at the cutoff, and that removing later reviews leaves the ranking
features unchanged. Corpus selection still uses counts that can include later
activity, and demo dates without a snapshot use full-index statistics.

### Search and Product Scores

`temporal_search.py` runs BM25 (k1 = 0.9, b = 0.4, same as I used in MP2) over passages
and takes the top 1,000. Then it turns passage scores into product scores. My first
version averaged each product's top 3 passages, but products with one high-scoring review
kept showing up at the top. Now it averages the top 5 and fills missing slots with the
lowest retrieved score, so a product needs several good matching reviews to rank high.

### Time Signals

`temporal_features.py`, all as of the reference date:

- Recency = 0.5 ^ (age in days / 365). Age is counted from the launch date, which I take
  as the earlier of Amazon's "Date First Available" and the first review. A brand-new
  product gets 1, a one-year-old product 0.5. (Without the listing date, everything
  launched before 2020 looked like it launched on 2020-01-01, because that's where my
  data starts.)
- Momentum looks at the last 26 weeks, split into two 13-week halves, and averages two
  parts:
  - volume: log of (recent reviews + 10) / (earlier reviews + 10), minus the same thing
    for the whole category, squashed with tanh. Using a ratio means a product isn't
    favoured just for having lots of reviews, the +10 stops a jump from 1 to 4 reviews
    from looking huge, and subtracting the category removes market-wide ups and downs.
    My first version didn't subtract the category, and almost every product came out
    negative because overall review volume in the dataset was shrinking.
  - sentiment: change in average star rating between the two halves, minus the
    category's change, divided by 4.
  Products with fewer than 20 reviews so far get momentum 0, since there isn't enough
  history to tell.
- Rating (not a time signal) = average stars over the past year. I added it later as a
  control, to check whether the time signals were doing anything beyond "good products
  rank higher".

### Reranking

`rank.py` takes the top 100 BM25 products and re-ranks them by

    score = 1 * BM25 + beta * recency + gamma * momentum + delta * rating

with every signal scaled to 0-1. The weights don't need to add up to anything; only their
ratios matter. Reranking is limited to the top 100 BM25 candidates.

## Evaluation

There are no relevance judgments for "what was the best earbud on 2022-07-01", so I had
to make a proxy. The idea from the proposal: a product is relevant to a query if its
reviews talk positively about what the query asks for. I deliberately based it on what
reviews say rather than how many reviews there are, because momentum is built from
review counts and I wanted the judgments to measure a different outcome.

How it works:

1. I wrote 20 queries (`eval/queries.json`) and tagged each with the aspects it asks
   about, from 13 aspects like noise cancelling, battery, comfort, fit, mic, connection
   and price.
2. `aspects.py` splits reviews into clauses and decides if a clause about an aspect is
   positive or negative. It uses VADER plus a list of earbud-specific phrases, because
   VADER missed some product-specific complaints in my checks. For example, it
   rated "doesn't cancel noise" as positive and "battery dies after 2 hours" as
   neutral.
3. `judge.py` computes, for each product and aspect, the share of positive mentions
   (with at least 5 mentions), and turns that into a grade from 0 to 3 based on how the
   product compares with the others (top 10%, 30%, 60%). For queries with two aspects,
   the product gets the lower of the two grades.
4. I made two versions of this:
   - past: using reviews from the year before the reference date
   - future: using reviews from the six months after it. This measures how favorably later
     buyers discussed the query aspects. These reviews supply the evaluation labels,
     while the ranking features use review histories through the reference date.
5. I tuned the weights on 2022-01-01 only, then tested on 2022-07-01 and 2023-01-01
   without changing them. Significance is a paired randomization test over the 40 test
   query/date pairs.

### Results (nDCG@10)

Results below use the future proxy. The weights are ordered as BM25, recency,
momentum, and rating. The change, wins/ties/losses, and p-value compare each
row with the ranking in the "vs" column across the two test dates.

| Ranking | Weights | 2022-01 (tuning) | 2022-07 | 2023-01 | vs | change | wins/ties/losses | p |
|---|---|---|---|---|---|---|---|---|
| BM25 only | 1/0/0/0 | 0.211 | 0.186 | 0.153 | | | | |
| + recency | 1/2/0/0 | 0.270 | 0.290 | 0.292 | BM25 | +0.122 | 34/1/5 | <0.001 |
| + momentum | 1/0/3/0 | 0.253 | 0.225 | 0.265 | BM25 | +0.075 | 34/0/6 | <0.001 |
| + recency + momentum | 1/0.8/2/0 | 0.285 | 0.266 | 0.284 | + recency | -0.016 | 17/0/23 | 0.19 |
| rating only | 0/0/0/1 | 0.242 | 0.270 | 0.283 | BM25 | +0.107 | 32/0/8 | <0.001 |
| BM25 + rating | 1/0/0/3 | 0.251 | 0.287 | 0.320 | BM25 | +0.134 | 35/0/5 | <0.001 |
| + recency + rating | 1/1.2/0/1.2 | 0.302 | 0.318 | 0.305 | BM25 + rating | +0.008 | 21/0/19 | 0.39 |
| all four | 1/1.2/0.8/0.8 | 0.317 | 0.331 | 0.318 | + recency + rating | +0.013 | 25/1/14 | 0.03 |

With the past proxy the picture is similar but the gains are bigger: recency adds +0.227
over BM25 (39 of 40 queries better), and on top of BM25 + rating it adds +0.026
(p = 0.047). Adding momentum to recency did not yield a clear gain (p = 0.49). Interestingly,
on the past proxy "rating only" (0.53 on both test dates) beats every ranker that doesn't
use rating, including BM25 + recency (0.42 and 0.48), but on the future proxy BM25 + recency scores higher at both dates. The past
proxy and the rating signal draw from the same reviews. It was the reason I added the future proxy in the first place.

Full output, including the untuned weights, is in `eval/results/summary.txt` and
`eval/results/per_query.csv`.

### Momentum Analysis

I was surprised by the momentum results, so I wrote `diagnose.py` to look at monthly
reference dates from 2021-01 to 2023-03 (about 42,000 product/date pairs). What I found
(`eval/results/diagnosis.txt`):

- Volume momentum was highest for newer products. Products under six months old have an average
  volume momentum of +0.70, and 93% of them are rising. Every older group is slightly
  negative.
- Increases in review volume tended to reverse. A product whose reviews went up over the last 8 weeks tends
  to go down in the next few weeks (correlation -0.24). The exception is new products,
  where the trend does continue a bit (+0.14 to +0.15). For products over three years
  old the reversal is strongest (-0.27). Sales and promotions are one possible explanation. I did not test it.
- Since most products in the candidate lists are over a year old, the weaker results for older products may help explain why momentum added
  little to the rankings.
- Of the signals I compared, past-year ratings had the strongest correlation
  with positive sentiment in the next six months (correlation 0.60). Recency and
  momentum are both around 0.14-0.15.
- The share of positive opinions was lower for older products: about 82% positive opinions under
  six months, 77% at 6-12 months, 73% at one to two years, about 70% after that.

I also checked whether Amazon merging reviews across listings might affect the pattern
(155 products have reviews from long before their listing date), but leaving them out
did not materially change the diagnostic results.

### Manual Check of Sentiment Labels

Since the whole evaluation depends on the automatic positive/negative labels, I labelled
150 sampled clauses myself in the app's validation tab, without seeing the automatic
labels.

Agreement was 68.7% (Cohen's kappa 0.53). Among the 87 clauses for which both
the system and I assigned a positive or negative label, we agreed on 84. Across
the full sample, most disagreements involved neutral labels and were roughly
balanced in direction.

The hand check also caught two bugs. "pair" as in "a pair of earbuds" was being counted
as the pairing aspect, and complaints without obvious sentiment words ("connection
issues", "wouldn't connect", "could be better") were missed. I fixed both and reran
everything. The results above use the fixed version, and the agreement figures above are for the version before those fixes. I did
not repeat the manual check after the changes.

## Limitations

- The relevance proxy is automatic and only knows my 13 aspects, so parts of a query
  like "small ears" or "for flights" are ignored when grading. The hand check was done
  by one person (me), on the older version of the labeller.
- The relationship between product age and review sentiment is observational.
  It could reflect differences between product cohorts as well as changes over
  time. The future proxy measures later buyer sentiment on the tagged aspects,
  which is only one part of search relevance at the reference date.
- The corpus uses an overall rating count and a review count from the full
  collection window to select products. Those counts can include activity after
  the reference date, so the snapshot results can still be affected by which
  products were eligible for inclusion.
- The paired tests compare several ranking configurations. No adjustment for
  multiple comparisons is reported, so p-values near 0.05 should be interpreted
  cautiously.
- Only one category, only data up to September 2023, and only three reference dates with
  one used for tuning. Some tuned weights hit the edge of my grid (3.0).
- In the web demo, dates without a snapshot index use the full index with a date filter,
  so IDF there includes some later reviews. The evaluation only uses snapshot indexes.
- From the proposal, I didn't get to the LLM query decomposition from MP2 or learned
  weights (learning to rank).

If I continued, the first thing I'd try is using momentum only for products under about
a year old, since the diagnostic results suggest that recent review trends are more likely
to persist for newer products. After that, I'd want a
rolling evaluation over many dates, and dense retrieval to deal with negations like
"not noise cancelling" that are difficult to handle with term matching.

## Files

- `app.py`: Streamlit web demo
- `run_sample.py`: end-to-end run on synthetic data (`run_sample.sh` just calls it)
- `src/prepare_corpus.py`: raw Amazon files to passage corpus, product list and review timeline
- `src/build_index.py`: full BM25 index plus one snapshot index per reference date
- `src/temporal_search.py`: BM25 passage search up to a date, product scores
- `src/temporal_features.py`: recency, momentum and rating as of a date
- `src/rank.py`: combines the signals and re-ranks (also has a command line interface)
- `src/aspects.py`: aspect keywords and clause-level positive/negative labelling
- `src/extract_aspects.py`: runs the labelling over the whole corpus
- `src/judge.py`: relevance proxy (past and future), plus the hand-check export and scoring
- `src/evaluate.py`: the nDCG experiments, weight tuning and significance tests
- `src/diagnose.py`: the momentum and recency analysis
- `eval/queries.json`: the 20 test queries
- `eval/results/`: outputs from my full-data run
- `eval/proxy_check.csv`, `eval/proxy_check.key.csv`: my hand labels and the automatic ones
- `tests/`: fake data generator and the leakage tests

The `data/` folder (corpus and indexes) isn't in the repo. The commands above rebuild it.

## References

- Hou et al. 2024. Bridging Language and Items for Retrieval and Recommendation. arXiv:2403.03952 (Amazon Reviews 2023)
- Lin et al. 2021. Pyserini: A Python Toolkit for Reproducible Information Retrieval Research with Sparse and Dense Representations. SIGIR.
- Hutto and Gilbert 2014. VADER: A Parsimonious Rule-based Model for Sentiment Analysis of Social Media Text. ICWSM.
- Smucker, Allan and Carterette 2007. A Comparison of Statistical Significance Tests for Information Retrieval Evaluation. CIKM.
