"""Is the machine itself the problem?

Runs the same queries with different thread counts, back to back and in a rotating order,
so that every thread count sees the same conditions (heat, clock speed, background load).
Every single measurement is printed.

Run:  uv run python benchmarks/drift_test.py
Use a normal PowerShell window (not the PyCharm terminal) and keep it in the foreground.
Plug the laptop in, choose the best-performance power mode, close other programs, and
watch the CPU speed in Task Manager (Performance > CPU) while it runs. About 1-2 minutes.
"""
import statistics
import time

from bench_openmp import K, LANG, load_queries, timed
from search_engine import parallel_cpu
from search_engine.config import ROOT, load_config
from search_engine.index_io import load_index

ROUNDS = 8
N_QUERIES = 3000


def main():
    cfg = load_config()
    ds_cfg = cfg["datasets"][LANG]
    k1, b = cfg["bm25"]["k1"], cfg["bm25"]["b"]
    index = load_index(ROOT / ds_cfg["index_dir"])
    max_threads = parallel_cpu.default_threads()
    counts = sorted({1, 2, 4, 8, max_threads} & set(range(1, max_threads + 1)))

    titles = load_queries(cfg, ds_cfg)[:N_QUERIES]
    q_terms, q_offsets = parallel_cpu.prepare_queries(titles, index)
    n_queries = len(q_offsets) - 1
    print(f"index: {index.n_docs} passages | {n_queries} queries per call | threads tested: {counts}")

    for n in (1, counts[-1]):                       # warm-up
        parallel_cpu.score_prepared(q_terms, q_offsets[:301], index, K, k1, b, n)

    times = {n: [] for n in counts}
    ratios = {n: [] for n in counts}                # speedup against 1 thread of the SAME round
    start = time.perf_counter()
    print(f"\n{'round':>5} {'threads':>7} {'seconds':>8} {'queries/s':>10} {'at (s)':>7}")
    for r in range(ROUNDS):
        shift = r % len(counts)
        order = counts[shift:] + counts[:shift]     # rotate the order every round
        this_round = {}
        for n in order:
            _, t = timed(lambda: parallel_cpu.score_prepared(q_terms, q_offsets, index, K, k1, b, n))
            this_round[n] = t
            times[n].append(t)
            print(f"{r + 1:>5} {n:>7} {t:>8.2f} {n_queries / t:>10,.0f} {time.perf_counter() - start:>7.0f}")
        for n in counts:
            ratios[n].append(this_round[1] / this_round[n])

    print(f"\n{'threads':>7} {'median s':>9} {'min s':>7} {'max s':>7} "
          f"{'speedup vs 1 thread, same round (median, min-max)':>52}")
    for n in counts:
        r = ratios[n]
        print(f"{n:>7} {statistics.median(times[n]):>9.2f} {min(times[n]):>7.2f} {max(times[n]):>7.2f} "
              f"{statistics.median(r):>14.2f}x  ({min(r):.2f}x - {max(r):.2f}x)")


if __name__ == "__main__":
    main()