"""Benchmark of the three versions on the same queries and the same corpora.

  V0  brute force : no index, every passage is analyzed again for every query
  V1  inverted index, NumPy, one core
  V2  inverted index, C++ kernel with OpenMP (1, 2, 4, 8 threads)

Every number is end to end: it includes the analysis of the query. V2 also reports the
C++ kernel alone. Writes results/versions.csv (overwritten); then run plot_results.py.

Run:  uv run python benchmarks/bench_versions.py           (about 5 minutes)
Same conditions as the other benchmarks: normal PowerShell window in the foreground, plugged in,
best-performance power mode, other programs closed.
"""
import argparse
import csv
import random
import statistics
import time

import numpy as np
from datasets import load_from_disk

from search_engine import brute_force, parallel_cpu
from search_engine.config import ROOT, load_config
from search_engine.engine import search
from search_engine.index_io import load_index
from search_engine.index_prefix import prefix_index

LANG = "en"
K = 10
DEFAULT_SIZES = [5_000, 10_000, 20_000, 50_000, 100_000, 250_000, 500_000]   # + the full index
FIELDS = ["version", "threads", "n_passages", "n_queries", "ms_per_query", "ms_per_query_best",
          "queries_per_s", "kernel_ms_per_query", "python_ms_per_query", "speedup_vs_1_thread",
          "postings_per_query", "mismatches"]


def timed(fn):
    start = time.perf_counter()
    result = fn()
    return result, time.perf_counter() - start


def ids(results):
    return [[d for d, _ in r] for r in results]


def pick_queries(ds, cfg, n_smallest, n_queries):
    """Titles of articles found in the smallest corpus, so every size knows these words."""
    head = ds.select(range(n_smallest))
    titles = dict(zip(head["article_id"], head["title"]))
    article_ids = sorted(titles)
    chosen = random.Random(cfg["seed"]).sample(article_ids, min(n_queries, len(article_ids)))
    return [titles[i] for i in chosen]


def measure_v0(texts, queries, k1, b):
    results, times = [], []
    for q in queries:
        res, t = timed(lambda: brute_force.search(q, texts, k=K, k1=k1, b=b))
        results.append(res)
        times.append(t)
    return results, times


def measure_v1_v2(index, queries, counts, k1, b, rounds):
    """V1 and V2 in the same rounds, with the thread counts in a rotating order."""
    n_q = len(queries)
    for q in queries[:50]:                                       # warm-up
        search(q, index, k=K, k1=k1, b=b)
    q_terms, q_offsets = parallel_cpu.prepare_queries(queries, index)
    for n in (1, counts[-1]):
        parallel_cpu.score_prepared(q_terms, q_offsets[:101], index, K, k1, b, n)
    postings = float(np.diff(index.offsets)[q_terms].sum(dtype=np.int64)) / n_q

    v1_times, py_times = [], []
    kernel = {n: [] for n in counts}
    ratios = {n: [] for n in counts}
    for r in range(rounds):
        v1_results, t = timed(lambda: [search(q, index, k=K, k1=k1, b=b) for q in queries])
        v1_times.append(t)
        (q_terms, q_offsets), t = timed(lambda: parallel_cpu.prepare_queries(queries, index))
        py_times.append(t)
        shift = r % len(counts)
        this_round = {}
        for n in counts[shift:] + counts[:shift]:
            this_round[n] = timed(lambda: parallel_cpu.score_prepared(
                q_terms, q_offsets, index, K, k1, b, n))[1]
            kernel[n].append(this_round[n])
        for n in counts:
            ratios[n].append(this_round[1] / this_round[n])

    v2_results = parallel_cpu.to_results(
        *parallel_cpu.score_prepared(q_terms, q_offsets, index, K, k1, b, counts[-1]))
    mismatches = sum(a != c for a, c in zip(ids(v1_results), ids(v2_results)))
    return dict(n_q=n_q, postings=postings, v1_times=v1_times, py_times=py_times, kernel=kernel,
                ratios=ratios, v1_results=v1_results, mismatches=mismatches)


def fmt(ms):
    return f"{ms / 1000:.1f} s" if ms >= 1000 else f"{ms:.2f} ms" if ms >= 1 else f"{ms * 1000:.0f} us"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sizes", type=int, nargs="*", default=DEFAULT_SIZES)
    ap.add_argument("--v0-max", type=int, default=20_000, help="largest size where V0 is run")
    ap.add_argument("--v0-queries", type=int, default=5)
    ap.add_argument("--queries", type=int, default=1000)
    ap.add_argument("--rounds", type=int, default=3)
    ap.add_argument("--threads", type=int, nargs="*", default=None)
    args = ap.parse_args()

    cfg = load_config()
    ds_cfg = cfg["datasets"][LANG]
    k1, b = cfg["bm25"]["k1"], cfg["bm25"]["b"]
    if not parallel_cpu.library_available() or not parallel_cpu.has_openmp():
        raise SystemExit("Build the C++ library with OpenMP first (native/build.bat or build.sh).")
    full = load_index(ROOT / ds_cfg["index_dir"])
    ds = load_from_disk(str(ROOT / ds_cfg["passages_dir"]))
    max_threads = parallel_cpu.default_threads()
    counts = sorted(set(args.threads) | {1}) if args.threads else \
        sorted({1, 2, 4, 8, max_threads} & set(range(1, max_threads + 1)))
    sizes = sorted({n for n in args.sizes if 0 < n < full.n_docs}) + [full.n_docs]
    queries = pick_queries(ds, cfg, sizes[0], args.queries)
    print(f"{len(queries)} queries (same for every size) | sizes {sizes} | threads {counts} "
          f"| V0 up to {args.v0_max:,} passages with {args.v0_queries} queries")

    rows, table = [], []
    for size in sizes:
        index = prefix_index(full, size)
        m = measure_v1_v2(index, queries, counts, k1, b, args.rounds)
        n_q = m["n_q"]
        common = {"n_passages": size, "postings_per_query": round(m["postings"])}
        py_med, py_best = statistics.median(m["py_times"]), min(m["py_times"])
        entry = {"size": size}

        if size <= args.v0_max:
            texts = list(ds.select(range(size))["text"])
            v0_results, v0_times = measure_v0(texts, queries[:args.v0_queries], k1, b)
            mism = sum(a != c for a, c in zip(ids(v0_results), ids(m["v1_results"][:len(v0_results)])))
            ms = statistics.median(v0_times) * 1000
            rows.append({**common, "version": "v0_brute_force", "threads": 1, "n_queries": len(v0_times),
                         "ms_per_query": ms, "ms_per_query_best": min(v0_times) * 1000,
                         "queries_per_s": 1000 / ms, "kernel_ms_per_query": ms, "mismatches": mism})
            entry["v0"] = ms
            if mism:
                print(f"WARNING: V0 and V1 differ on {mism} queries at {size} passages")

        ms = statistics.median(m["v1_times"]) / n_q * 1000
        rows.append({**common, "version": "v1_index", "threads": 1, "n_queries": n_q,
                     "ms_per_query": ms, "ms_per_query_best": min(m["v1_times"]) / n_q * 1000,
                     "queries_per_s": 1000 / ms, "kernel_ms_per_query": ms, "mismatches": 0})
        entry["v1"] = ms

        for n in counts:
            k_med, k_best = statistics.median(m["kernel"][n]), min(m["kernel"][n])
            ms = (py_med + k_med) / n_q * 1000
            rows.append({**common, "version": "v2_openmp", "threads": n, "n_queries": n_q,
                         "ms_per_query": ms, "ms_per_query_best": (py_best + k_best) / n_q * 1000,
                         "queries_per_s": 1000 / ms, "kernel_ms_per_query": k_med / n_q * 1000,
                         "python_ms_per_query": py_med / n_q * 1000,
                         "speedup_vs_1_thread": statistics.median(m["ratios"][n]),
                         "mismatches": m["mismatches"]})
            entry[f"v2_{n}"] = ms
        if m["mismatches"]:
            print(f"WARNING: V1 and V2 differ on {m['mismatches']} queries at {size} passages")
        table.append(entry)
        print(f"  done: {size:,} passages")

    out = ROOT / "results" / "versions.csv"
    out.parent.mkdir(exist_ok=True)
    with open(out, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=FIELDS)
        writer.writeheader()
        for r in rows:
            writer.writerow({k: (round(v, 5) if isinstance(v, float) else v) for k, v in r.items()})

    last = counts[-1]
    print(f"\nTime per query, end to end, including the analysis of the query")
    print(f"{'passages':>10} {'V0 brute force':>15} {'V1 index':>10} {'V2 1 thread':>12} "
          f"{'V2 ' + str(last) + ' threads':>13} {'V1 vs V0':>10} {'V2 vs V1':>9}")
    for e in table:
        v0 = fmt(e["v0"]) if "v0" in e else "-"
        gain01 = f"{e['v0'] / e['v1']:.0f}x" if "v0" in e else "-"
        print(f"{e['size']:>10,} {v0:>15} {fmt(e['v1']):>10} {fmt(e['v2_1']):>12} "
              f"{fmt(e[f'v2_{last}']):>13} {gain01:>10} {e['v1'] / e[f'v2_{last}']:>8.1f}x")
    print("\nresults written to", out)


if __name__ == "__main__":
    main()