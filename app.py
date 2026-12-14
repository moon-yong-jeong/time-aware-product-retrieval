"""Streamlit demo for reference-date search and manual sentiment checks.

Run with `streamlit run app.py`. The demo uses data/sample if data/earbuds
is unavailable.
"""
import csv
import os
import sys
from datetime import date, datetime, timedelta, timezone

import pandas as pd
import streamlit as st

ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(ROOT, "src"))
os.environ.setdefault("OPENAI_API_KEY", "unused")  # pyserini 1.x imports an OpenAI client eagerly

from rank import TimeAwareRanker, fuse  # noqa: E402
from temporal_features import date_to_day  # noqa: E402

PRESETS = {  # short label -> ((beta=recency, gamma=momentum, delta=rating), description)
    "Best in evaluation": ((1.2, 0.8, 0.8), "Recency + momentum + rating. Best combination on the "
                           "future proxy (weights tuned on 2022-01-01)."),
    "Recency only": ((2.0, 0.0, 0.0), "BM25 + recency, tuned."),
    "Recency + rating": ((1.2, 0.0, 3.0), "Best combination on the past proxy. Rating-heavy, so "
                         "results vary less with the query."),
    "Untuned": ((0.2, 0.3, 0.0), "Recency + momentum with the initial, untuned weights."),
    "BM25 only": ((0.0, 0.0, 0.0), "Text relevance only, no time signals."),
    "Custom": (None, "Set the weights with the sliders below."),
}
EXAMPLES = ["noise cancelling earbuds with long battery life", "comfortable earbuds for small ears",
            "earbuds with a clear microphone for work calls", "waterproof earbuds for running and workouts",
            "cheap earbuds with good sound quality", "earbuds with a stable bluetooth connection"]
CHECK_FILE = os.path.join(ROOT, "eval", "proxy_check.csv")

st.set_page_config(page_title="Time-Aware Product Retrieval", layout="wide")


def default_data_dir():
    for d in ("data/earbuds", "data/sample"):
        if os.path.exists(os.path.join(ROOT, d, "indexes", "full")):
            return d
    return "data/earbuds"


@st.cache_resource(show_spinner="Loading index and review timeline...")
def load_ranker(data_dir):
    return TimeAwareRanker(os.path.join(ROOT, data_dir))


@st.cache_resource(show_spinner="Loading aspect opinions...")
def load_judge(data_dir):
    path = os.path.join(ROOT, data_dir, "aspect_mentions.csv")
    if not os.path.exists(path):
        return None
    from judge import Judge
    return Judge(os.path.join(ROOT, data_dir))


def day_to_date(day):
    return datetime.fromtimestamp(day * 86400, tz=timezone.utc).date()


def query_aspects(query):
    try:
        from aspects import ASPECT_RE
    except ImportError:
        return []
    q = query.lower()
    return [a for a, rx in ASPECT_RE.items() if rx.search(q)]


def run_search(ranker, query, ref_date, weights, top, candidates):
    b, g, d = weights
    cands, mode = ranker.candidates(query, ref_date.isoformat(), candidates=candidates)
    return fuse(cands, 1.0, b, g, top=top, delta=d), mode


def results_table(results):
    return pd.DataFrame([{
        "#": r["rank"],
        "product": r["title"][:80],
        "score": round(r["score"], 3),
        "BM25 (norm)": round(r["bm25_norm"], 3),
        "recency": round(r["recency"], 3),
        "momentum": round(r["momentum"], 2),
        "rating (1y)": round(r["rating_1y"], 2),
        "reviews, last 26w": r["window_reviews"],
        "launched": day_to_date(r["launch_day"]).isoformat() if r["launch_day"] is not None else "",
    } for r in results]).set_index("#")


def timeline_chart(ranker, asin, ref_date, show_after):
    ref = date_to_day(ref_date.isoformat())
    days = ranker.features.days.get(asin, [])
    start = ref - 7 * 104
    end = ref + 7 * 26 if show_after else ref
    weeks = {}
    for d in days:
        if start < d <= end:
            wk = start + ((d - start) // 7) * 7
            weeks[wk] = weeks.get(wk, 0) + 1
    rows = [{"week": day_to_date(w), "reviews": weeks.get(w, 0),
             "period": "after reference date" if w >= ref else "before reference date"}
            for w in range(start, end, 7)]
    df = pd.DataFrame(rows)
    try:
        import altair as alt
        line = alt.Chart(df).mark_bar().encode(
            x=alt.X("week:T", title=None), y=alt.Y("reviews:Q", title="reviews per week"),
            color=alt.Color("period:N", scale=alt.Scale(domain=["before reference date", "after reference date"],
                                                         range=["#4c78a8", "#c7c7c7"]), legend=None))
        rule = alt.Chart(pd.DataFrame({"x": [ref_date]})).mark_rule(color="red").encode(x="x:T")
        st.altair_chart((line + rule).properties(height=180), width="stretch")
    except ImportError:
        st.bar_chart(df.set_index("week")["reviews"])


def product_details(ranker, judge, r, ref_date, aspects, show_after):
    st.markdown(f"**{r['title']}**")
    c1, c2 = st.columns([3, 2])
    with c1:
        st.caption(f"Best-matching review passage ({r['best_passage_date']}):")
        st.write(r["best_passage"][:600])
    with c2:
        if judge and aspects:
            ref = date_to_day(ref_date.isoformat())
            st.caption("Opinions about the query's aspects, past year:")
            for a in aspects:
                pos, n = judge.aspect_stats(r["parent_asin"], a, ref)
                share = f"{pos / n:.0%} positive" if n else "no mentions"
                st.write(f"- {a}: {n} reviews, {share}")
        f = r
        st.caption("Momentum parts: "
                   f"volume {f['volume_momentum']:+.2f}, star trend {f['sentiment_momentum']:+.2f}"
                   + ("  (cold start: too little history)" if f["cold_start"] else ""))
    timeline_chart(ranker, r["parent_asin"], ref_date, show_after)


# Sidebar
st.sidebar.title("Time-Aware Product Retrieval")
data_dir = st.sidebar.text_input("Data folder", default_data_dir())
if not os.path.exists(os.path.join(ROOT, data_dir, "indexes", "full")):
    st.error(f"No index in {data_dir}. Build one first (see README), or run ./run_sample.sh "
             "and use data/sample.")
    st.stop()
ranker = load_ranker(data_dir)
judge = load_judge(data_dir)

all_days = [d for ds in ranker.features.days.values() for d in (ds[0], ds[-1])]
first_day, last_day = day_to_date(min(all_days)), day_to_date(max(all_days))
default_ref = min(max(date(2022, 7, 1), first_day), last_day)
ref_date = st.sidebar.slider("Reference date (search the market as of)", min_value=first_day + timedelta(days=180),
                             max_value=last_day, value=default_ref, format="YYYY-MM-DD")
preset = st.sidebar.selectbox("Ranking weights", list(PRESETS))
preset_w, preset_desc = PRESETS[preset]
st.sidebar.caption(preset_desc)
w = preset_w or (0.2, 0.3, 0.0)
disabled = preset_w is not None
beta = st.sidebar.slider("Recency weight (beta)", 0.0, 3.0, w[0], 0.1, disabled=disabled)
gamma = st.sidebar.slider("Momentum weight (gamma)", 0.0, 3.0, w[1], 0.1, disabled=disabled)
delta = st.sidebar.slider("Rating weight (delta)", 0.0, 3.0, w[2], 0.1, disabled=disabled)
weights = w if disabled else (beta, gamma, delta)
top = st.sidebar.number_input("Results", 5, 50, 10)
candidates = st.sidebar.number_input("BM25 candidates to re-rank", 20, 500, 100, step=20)
st.sidebar.caption("score = BM25 (min-max) + beta * recency + gamma * momentum + delta * rating. "
                   "Every signal uses only reviews dated on or before the reference date.")

tab_search, tab_compare, tab_valid = st.tabs(["Search", "Compare dates", "Evaluation Tool: Validation"])

# Search
# Keep both query fields in sync before Streamlit reruns the page.
def set_query(q):
    st.session_state.active_query = q
    st.session_state.query_box = q
    st.session_state.cq_box = q


def use_example():
    """Run a search with the selected example."""
    if st.session_state.get("example"):
        set_query(st.session_state.example)


st.session_state.setdefault("active_query", EXAMPLES[0])
st.session_state.setdefault("query_box", EXAMPLES[0])
st.session_state.setdefault("cq_box", EXAMPLES[0])

with tab_search:
    with st.form("search_form", border=False):
        c_q, c_b = st.columns([6, 1], vertical_alignment="bottom")
        c_q.text_input("Query", key="query_box",
                       placeholder="e.g. comfortable earbuds with long battery life")
        c_b.form_submit_button("Search", type="primary", width="stretch",
                               on_click=lambda: set_query(st.session_state.query_box))
    st.selectbox("Example queries", EXAMPLES, index=None, key="example",
                 placeholder="Pick an example to search it", on_change=use_example)
    show_after = st.checkbox("Show what happened after the reference date (greyed out in the timelines)")
    query = st.session_state.active_query
    if query.strip():
        results, mode = run_search(ranker, query, ref_date, weights, top, candidates)
        st.caption(f"Reference date {ref_date}  |  index mode: {mode} "
                   + ("(snapshot index: IDF from the past only)" if mode == "snapshot"
                      else "(full index + date filter)")
                   + f"  |  weights beta={weights[0]}, gamma={weights[1]}, delta={weights[2]}")
        if not results:
            st.warning("No matching reviews before this date.")
        else:
            st.dataframe(results_table(results), width="stretch")
            aspects = query_aspects(query)
            for r in results:
                with st.expander(f"{r['rank']}. {r['title'][:90]}"):
                    product_details(ranker, judge, r, ref_date, aspects, show_after)

# Compare
with tab_compare:
    with st.form("compare_form", border=False):
        f_q, f_b = st.columns([5, 1.3], vertical_alignment="bottom")
        f_q.text_input("Query", key="cq_box")
        f_b.form_submit_button("Compare", type="primary", width="stretch",
                               on_click=lambda: set_query(st.session_state.cq_box))
    cq = st.session_state.active_query
    c1, c2 = st.columns(2)
    d1 = c1.date_input("Date A", date(2022, 1, 1), min_value=first_day, max_value=last_day)
    d2 = c2.date_input("Date B", date(2023, 1, 1), min_value=first_day, max_value=last_day)
    if cq.strip():
        ra, _ = run_search(ranker, cq, d1, weights, top, candidates)
        rb, _ = run_search(ranker, cq, d2, weights, top, candidates)
        rank_a = {r["parent_asin"]: r["rank"] for r in ra}
        for col, res, other, label in ((c1, ra, {r["parent_asin"]: r["rank"] for r in rb}, d1),
                                       (c2, rb, rank_a, d2)):
            col.markdown(f"**As of {label}**")
            col.dataframe(pd.DataFrame([{
                "#": r["rank"], "product": r["title"][:60],
                "momentum": round(r["momentum"], 2), "recency": round(r["recency"], 2),
                "other date": str(other.get(r["parent_asin"], "-"))} for r in res]).set_index("#"),
                width="stretch")
        st.caption("'other date' = the product's rank at the other reference date ('-' = not in its top list).")

# Validation
with tab_valid:
    st.info("This tab does not change the search results. It checks the automatic positive/negative "
            "labels that the relevance proxy (used to score the rankings in the evaluation) is built "
            "from, by comparing them with your own labels.")
    st.markdown("Label review clauses to check the automatic aspect-sentiment labels used by the "
                "relevance proxy. Judge only the sentiment **toward the named aspect**. The automatic "
                "labels stay hidden until you ask for the agreement score.")
    from judge import export_check, key_path, score_check

    if not os.path.exists(CHECK_FILE):
        n = st.number_input("Clauses to sample", 30, 300, 150, step=30)
        if st.button("Create a labelling sample"):
            export_check(os.path.join(ROOT, data_dir), CHECK_FILE, int(n))
            st.rerun()
    else:
        with open(CHECK_FILE, newline="", encoding="utf-8") as f:
            rows = list(csv.DictReader(f))
        done = sum(1 for r in rows if (r.get("human_label") or "").strip())
        st.progress(done / len(rows), text=f"{done} / {len(rows)} labelled")
        todo = [r for r in rows if not (r.get("human_label") or "").strip()]

        def save(row_id, value):
            for r in rows:
                if r["id"] == row_id:
                    r["human_label"] = value
            with open(CHECK_FILE, "w", newline="", encoding="utf-8") as f:
                wr = csv.DictWriter(f, fieldnames=["id", "aspect", "clause", "human_label"])
                wr.writeheader()
                wr.writerows({k: r.get(k, "") for k in ("id", "aspect", "clause", "human_label")} for r in rows)

        if todo:
            cur = todo[0]
            st.markdown(f"#### Aspect: `{cur['aspect']}`")
            st.markdown(f"> {cur['clause']}")
            b1, b2, b3, b4 = st.columns(4)
            if b1.button("Positive (1)", width="stretch"):
                save(cur["id"], "1")
                st.rerun()
            if b2.button("Negative (-1)", width="stretch"):
                save(cur["id"], "-1")
                st.rerun()
            if b3.button("Neutral / not about it (0)", width="stretch"):
                save(cur["id"], "0")
                st.rerun()
            if b4.button("Undo last", width="stretch", disabled=done == 0):
                last = [r for r in rows if (r.get("human_label") or "").strip()][-1]
                save(last["id"], "")
                st.rerun()
        else:
            st.success("All clauses labelled.")
        if done and st.button("Show agreement with the automatic labels"):
            stats = score_check(CHECK_FILE, quiet=True)
            if stats:
                st.code(stats["report"])
        st.caption(f"Labels are saved to {os.path.relpath(CHECK_FILE, ROOT)} after every click "
                   f"(automatic labels: {os.path.relpath(key_path(CHECK_FILE), ROOT)}). "
                   "Command line: python src/judge.py --data <data> --score-check eval/proxy_check.csv")
