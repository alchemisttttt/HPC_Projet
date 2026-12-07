"""Benchmark the OpenMP version: queries per second with 1, 2, 4, 8... threads.

Run from the project folder:  uv run python benchmarks/bench_openmp.py
Needs the index (build_index.py) and the compiled library (native/build.bat or build.sh).
"""
import csv
import random
import statistics
import time

import numpy as np

from search_engine import parallel_cpu
from search_engine.config import ROOT, load_config
from search_engine.engine import search
from search_engine.index_io import load_index

LANG = "en"
K = 10
BATCH = 20000        # queries per timed call (the 2000 titles are repeated if needed)
CHECK = 2000         # queries compared with V1, and used for the V1 timing
REPEATS = 5          # timed runs per thread count: we report the median


def load_queries(cfg, ds_cfg):
    """Article titles from make_queries.py, or sampled from the passages if the file is missing."""
    q_cfg = cfg.get("queries", {})
    path = ROOT / q_cfg.get("queries_dir", "data/queries") / f"queries_{LANG}.tsv"
    if path.exists():
        with open(path, encoding="utf-8") as f:
            return [line.rstrip("\n").split("\t", 1)[1] for line in f]
    from datasets import load_from_disk
    ds = load_from_disk(str(ROOT / ds_cfg["passages_dir"]))
    titles = dict(zip(ds["article_id"], ds["title"]))
    ids = sorted(titles)
    chosen = random.Random(cfg["seed"]).sample(ids, min(q_cfg.get("n_queries", 2000), len(ids)))
    return [titles[i] for i in chosen]


def timed(fn):
    start = time.perf_counter()
    result = fn()
    return result, time.perf_counter() - start


def main():
    cfg = load_config()
    ds_cfg = cfg["datasets"][LANG]
    k1, b = cfg["bm25"]["k1"], cfg["bm25"]["b"]

    index = load_index(ROOT / ds_cfg["index_dir"])
    if not parallel_cpu.has_openmp():
        raise SystemExit("The library was built without OpenMP. Rebuild with /openmp or -fopenmp.")
    max_threads = parallel_cpu.default_threads()

    titles = load_queries(cfg, ds_cfg)
    queries = (titles * (BATCH // len(titles) + 1))[:BATCH]
    check_queries = titles[:CHECK]
    print(f"index: {index.n_docs} passages, {len(index.lexicon)} terms, {len(index.doc_ids)} postings")
    print(f"batch: {len(queries)} queries | logical cores: {max_threads} | "
          f"scores array per thread: {index.n_docs * 8 / 1e6:.1f} MB")

    # 1. Python part, one core: analyze the queries and look up their term IDs
    python_times = []
    for _ in range(REPEATS):  # repeated runs: one run alone is too noisy
        (q_terms, q_offsets), t = timed(lambda: parallel_cpu.prepare_queries(queries, index))
        python_times.append(t)
    t_python = statistics.median(python_times)
    print(f"\nPython part (analyze + lookup): {t_python:.3f} s  -> stays on ONE core")

    # 2. NumPy V1, the sequential baseline (on the first CHECK queries)
    v1_results, t_v1 = timed(lambda: [search(q, index, k=K, k1=k1, b=b) for q in check_queries])
    v1_qps = len(check_queries) / t_v1
    print(f"NumPy V1 (sequential): {v1_qps:,.0f} queries/s")

    # 3. C++ kernel with 1, 2, 4, 8... threads
    thread_counts = sorted({1, 2, 4, 8, max_threads} & set(range(1, max_threads + 1)))
    warm_terms, warm_offsets = q_terms, q_offsets[:501]
    rows, t_one = [], None
    print(f"\n{'threads':>7} {'C++ time (s)':>13} {'queries/s':>11} {'speedup':>8} {'efficiency':>11}")
    for n in thread_counts:
        parallel_cpu.score_prepared(warm_terms, warm_offsets, index, K, k1, b, n)   # warm-up
        times = [timed(lambda: parallel_cpu.score_prepared(q_terms, q_offsets, index, K, k1, b, n))[1]
                 for _ in range(REPEATS)]
        t = statistics.median(times)
        t_one = t_one or t                      # the first entry is always 1 thread
        speedup = t_one / t
        qps = len(queries) / t
        rows.append({"version": f"openmp_{n}t", "lang": LANG, "n_passages": index.n_docs,
                     "n_queries": len(queries), "threads": n, "cpp_seconds": round(t, 4),
                     "queries_per_s": round(qps, 1), "speedup_vs_1_thread": round(speedup, 3),
                     "efficiency": round(speedup / n, 3)})
        print(f"{n:>7} {t:>13.4f} {qps:>11,.0f} {speedup:>7.2f}x {speedup / n:>10.0%}")

    # 4. What the numbers mean
    # 4. What the numbers mean. End to end = Python part + C++ part, which is the fair
    #    comparison with V1 (V1 also includes the query analysis).
    e2e_1 = len(queries) / (t_python + t_one)
    print(f"\nEnd to end with 1 thread: {e2e_1:,.0f} queries/s = {e2e_1 / v1_qps:.1f}x NumPy V1 "
          f"(this gain comes from C++, not from parallelism).")
    seq_fraction = t_python / (t_python + t_one)
    print(f"Sequential share (Python part / total with 1 thread): {seq_fraction:.1%}")
    print(f"Amdahl's law: the whole pipeline can never be more than {1 / seq_fraction:.1f}x "
          f"faster than 1 thread, whatever the number of threads.")
    best = min(rows, key=lambda r: r["cpp_seconds"])
    total = t_python + best["cpp_seconds"]
    e2e_best = len(queries) / total
    print(f"End to end with {best['threads']} threads: {e2e_best:,.0f} queries/s = "
          f"{e2e_best / v1_qps:.1f}x NumPy V1 and {e2e_best / e2e_1:.2f}x the 1-thread run "
          f"({t_python / total:.0%} of the time is the Python part).")

    # 5. Correctness: same top-10 as V1
    got = parallel_cpu.search_batch(check_queries, index, k=K, k1=k1, b=b, n_threads=max_threads)
    same_ids = sum([d for d, _ in g] == [d for d, _ in e] for g, e in zip(got, v1_results))
    gap = max((abs(a[1] - c[1]) for g, e in zip(got, v1_results) for a, c in zip(g, e)), default=0.0)
    print(f"\nCorrectness vs V1 on {len(check_queries)} queries: same doc IDs for "
          f"{same_ids}/{len(check_queries)}, max score gap {gap:.2e}")

    out = ROOT / "results" / "openmp.csv"
    out.parent.mkdir(exist_ok=True)
    new = not out.exists()
    with open(out, "a", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        if new:
            writer.writeheader()
        writer.writerows(rows)
    print("results added to", out)


if __name__ == "__main__":
    main()