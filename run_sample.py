"""Run the pipeline on synthetic data with `python run_sample.py`.

Builds a corpus and indexes under data/sample, then runs the leakage
checks, a search, the evaluation, and the diagnostics. Allow 1–2 minutes.
"""
import os
import subprocess
import sys
import time

ROOT = os.path.dirname(os.path.abspath(__file__))
PY = sys.executable
Q = "noise cancelling earbuds with long battery life"

STEPS = [
    ("Generate synthetic data", ["tests/make_sample_data.py", "data/raw_sample"], None),
    ("Build passage corpus", ["src/prepare_corpus.py", "--reviews", "data/raw_sample/Electronics.jsonl.gz",
                              "--meta", "data/raw_sample/meta_Electronics.jsonl.gz", "--out", "data/sample",
                              "--min-rating-number", "100", "--min-reviews", "30"], None),
    ("Build BM25 indexes (full + 3 snapshots)",
     ["src/build_index.py", "--data", "data/sample", "--snapshots", "2021-01-01", "2022-07-01",
      "2023-06-30", "--threads", "2"], "data/sample/index.log"),
    ("Leakage tests", ["tests/test_temporal.py"], None),
    ("BM25 search as of 2022-07-01", ["src/temporal_search.py", "--data", "data/sample",
                                      "--date", "2022-07-01", "--query", Q, "--top", "5"], None),
    ("Time-aware ranking as of 2022-07-01", ["src/rank.py", "--data", "data/sample", "--date", "2022-07-01",
                                             "--query", Q, "--top", "5", "--preset", "full"], None),
    ("Aspect sentiment extraction", ["src/extract_aspects.py", "--data", "data/sample", "--workers", "2"], None),
    ("Evaluation", ["src/evaluate.py", "--data", "data/sample", "--queries", "tests/sample_queries.json",
                    "--dates", "2021-06-30", "2022-07-01", "2023-06-30", "--candidates", "20",
                    "--out", "data/sample/eval_results"], None),
    ("Momentum diagnosis", ["src/diagnose.py", "--data", "data/sample", "--out", "data/sample/eval_results"], None),
]


def main():
    os.chdir(ROOT)
    env = dict(os.environ, OPENAI_API_KEY=os.environ.get("OPENAI_API_KEY", "unused"),
               PYTHONIOENCODING="utf-8")
    t0 = time.time()
    for i, (name, args, log) in enumerate(STEPS, 1):
        print(f"\n=== [{i}/{len(STEPS)}] {name} ===", flush=True)
        if log:
            os.makedirs(os.path.dirname(log), exist_ok=True)
            with open(log, "w") as f:
                rc = subprocess.run([PY] + args, stdout=f, stderr=subprocess.STDOUT, env=env).returncode
            print(f"(log: {log})")
        else:
            rc = subprocess.run([PY] + args, env=env).returncode
        if rc != 0:
            sys.exit(f"\nStep '{name}' failed (exit code {rc})." + (f" See {log}." if log else ""))
    print(f"\nSample pipeline OK in {time.time() - t0:.0f}s. Start the web demo with:\n"
          f"    streamlit run app.py\n(it uses data/sample when data/earbuds does not exist)")


if __name__ == "__main__":
    main()
