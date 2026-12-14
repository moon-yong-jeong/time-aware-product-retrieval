"""
Build Lucene (BM25) indexes with Pyserini.

  * full index          : every passage in the corpus (used for arbitrary-date search
                          with a post-retrieval date filter, e.g. the demo slider)
  * snapshot indexes    : one per reference date, containing ONLY passages dated on or
                          before that date. Used for experiments, because collection
                          statistics (IDF, avg. doc length) then also come from the past
                          only -- no information from the future leaks into scoring.

Example:
  python src/build_index.py --data data/earbuds --snapshots 2022-01-01 2022-07-01 2023-01-01
"""
import argparse
import json
import os
import shutil
import subprocess
import sys

from prepare_corpus import to_ms


def run_indexer(input_dir, index_dir, threads):
    if os.path.exists(index_dir):
        shutil.rmtree(index_dir)
    cmd = [sys.executable, "-m", "pyserini.index.lucene",
           "--collection", "JsonCollection",
           "--input", input_dir,
           "--index", index_dir,
           "--generator", "DefaultLuceneDocumentGenerator",
           "--threads", str(threads),
           "--storeRaw"]  # raw JSON keeps parent_asin / date available at search time
    env = dict(os.environ)
    env.setdefault("OPENAI_API_KEY", "unused")  # pyserini 1.x imports an OpenAI client eagerly
    print(" ".join(cmd), file=sys.stderr)
    subprocess.run(cmd, check=True, env=env)


def write_snapshot_corpus(docs_path, out_dir, cutoff_ms):
    os.makedirs(out_dir, exist_ok=True)
    n = 0
    with open(docs_path, encoding="utf-8") as f, \
            open(os.path.join(out_dir, "docs.jsonl"), "w", encoding="utf-8") as out:
        for line in f:
            if json.loads(line)["timestamp_ms"] <= cutoff_ms:
                out.write(line)
                n += 1
    return n


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", required=True, help="output dir of prepare_corpus.py")
    ap.add_argument("--snapshots", nargs="*", default=[], help="reference dates YYYY-MM-DD")
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--skip-full", action="store_true")
    args = ap.parse_args()

    corpus_dir = os.path.join(args.data, "corpus")
    idx_root = os.path.join(args.data, "indexes")
    if not args.skip_full:
        run_indexer(corpus_dir, os.path.join(idx_root, "full"), args.threads)

    for d in args.snapshots:
        snap_corpus = os.path.join(args.data, "snapshots", d)
        n = write_snapshot_corpus(os.path.join(corpus_dir, "docs.jsonl"), snap_corpus,
                                  to_ms(d, end_of_day=True))
        print(f"snapshot {d}: {n:,} passages", file=sys.stderr)
        run_indexer(snap_corpus, os.path.join(idx_root, f"snap_{d}"), args.threads)


if __name__ == "__main__":
    main()
