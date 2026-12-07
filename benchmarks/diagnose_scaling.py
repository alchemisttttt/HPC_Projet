"""Why does the kernel stop scaling on a big index?

Run from the project folder:  uv run python benchmarks/diagnose_scaling.py
Plug the laptop in, choose the best-performance power mode, close other programs, and
watch the CPU speed in Task Manager (Performance > CPU) while it runs. It takes a few minutes.
"""
import statistics

import numpy as np

from bench_openmp import K, LANG, load_queries, timed
from search_engine import parallel_cpu
from search_engine.config import ROOT, load_config
from search_engine.index_io import load_index

REPEATS = 2          # timed runs per measurement (median)
PER_CLASS = 1000     # queries per class
BATCH = 20000


def subset(q_terms, q_offsets, ids):
    """The queries `ids` as a new (q_terms, q_offsets) pair."""
    parts = [q_terms[q_offsets[i]:q_offsets[i + 1]] for i in ids]
    offsets = np.zeros(len(ids) + 1, dtype=np.int64)
    np.cumsum([len(p) for p in parts], out=offsets[1:])
    terms = np.concatenate(parts).astype(np.int32) if parts else np.zeros(0, dtype=np.int32)
    return terms, offsets


def kernel_time(index, terms, offsets, threads, k1, b):
    parallel_cpu.score_prepared(terms, offsets[:101], index, K, k1, b, threads)    # warm-up
    times = [timed(lambda: parallel_cpu.score_prepared(terms, offsets, index, K, k1, b, threads))[1]
             for _ in range(REPEATS)]
    return statistics.median(times)


def scaling_row(index, terms, offsets, thread_counts, k1, b):
    times = [kernel_time(index, terms, offsets, n, k1, b) for n in thread_counts]
    return times, [times[0] / t for t in times]


def main():
    cfg = load_config()
    ds_cfg = cfg["datasets"][LANG]
    k1, b = cfg["bm25"]["k1"], cfg["bm25"]["b"]
    index = load_index(ROOT / ds_cfg["index_dir"])
    max_threads = parallel_cpu.default_threads()
    thread_counts = sorted({1, 2, 4, 8, max_threads} & set(range(1, max_threads + 1)))

    titles = load_queries(cfg, ds_cfg)
    queries = (titles * (BATCH // len(titles) + 1))[:BATCH]
    q_terms, q_offsets = parallel_cpu.prepare_queries(queries, index)
    n_queries = len(queries)

    # postings read by each query = sum of the lengths of its posting lists
    df = np.diff(index.offsets)
    cum = np.concatenate([[0], np.cumsum(df[q_terms], dtype=np.int64)])
    postings = cum[q_offsets[1:]] - cum[q_offsets[:-1]]
    print(f"index: {index.n_docs} passages | {len(queries)} queries "
          f"({len(set(queries))} distinct) | {max_threads} logical cores")
    print(f"queries with no known term: {int((postings == 0).sum())}")
    print(f"postings read per query: mean {postings.mean():,.0f} | median {np.median(postings):,.0f} | "
          f"95th pct {np.percentile(postings, 95):,.0f} | max {postings.max():,}")

    # 1. cost per posting with one thread
    t1 = kernel_time(index, q_terms, q_offsets, 1, k1, b)
    total = int(postings.sum())
    print(f"\n[1] one thread: {t1:.2f} s for {n_queries} queries = {t1 / n_queries * 1e6:.0f} us per query")
    print(f"    {total:,} postings in total -> {t1 / total * 1e9:.2f} ns per posting "
          f"({total / t1 / 1e6:.0f} million postings/s)")
    print(f"    sequential data read: about {total * 8 / t1 / 1e9:.2f} GB/s "
          f"(doc_ids + tfs only; the random accesses to scores and doc_len come on top)")

    # 2. does scaling depend on how long the posting lists are?
    print(f"\n[2] speedup by query class (same number of queries in every column)")
    classes = [("short  (< 1,000 postings)", postings < 1000),
               ("medium (1,000 - 50,000)", (postings >= 1000) & (postings < 50000)),
               ("long   (>= 50,000)", postings >= 50000)]
    print(f"    {'class':28s} {'queries':>8s} " + " ".join(f"{n:>3d}t".rjust(8) for n in thread_counts))
    for name, mask in classes:
        ids = np.flatnonzero(mask)[:PER_CLASS]
        if len(ids) < 50:
            print(f"    {name:28s} {len(ids):>8d}   (too few queries, skipped)")
            continue
        terms, offsets = subset(q_terms, q_offsets, ids)
        _, speedups = scaling_row(index, terms, offsets, thread_counts, k1, b)
        print(f"    {name:28s} {len(ids):>8d} " + " ".join(f"{s:>7.2f}x" for s in speedups))

    # 3. does scaling depend on query variety (cache effect)?
    print(f"\n[3] the same number of queries, repeated or all different")
    hot_ids = np.tile(np.arange(min(1000, n_queries)), n_queries // min(1000, n_queries))
    hot_terms, hot_offsets = subset(q_terms, q_offsets, hot_ids)
    for name, (terms, offsets) in (("1,000 queries repeated", (hot_terms, hot_offsets)),
                                   ("all different", (q_terms, q_offsets))):
        times, speedups = scaling_row(index, terms, offsets, [1, thread_counts[-1]], k1, b)
        print(f"    {name:24s} 1 thread {times[0]:6.2f} s | {thread_counts[-1]} threads "
              f"{times[1]:6.2f} s | speedup {speedups[1]:.2f}x")

    print("\nsize of the arrays one thread touches at random: "
          f"scores {index.n_docs * 8 / 1e6:.1f} MB + doc_len {index.n_docs * 4 / 1e6:.1f} MB")


if __name__ == "__main__":
    main()