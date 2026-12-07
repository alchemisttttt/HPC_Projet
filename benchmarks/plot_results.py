"""Figures from results/versions.csv.

Run:  uv run python benchmarks/plot_results.py
Writes four PNG files in results/.
"""
import csv

import matplotlib

matplotlib.use("Agg")                       # draw to files, no window
import matplotlib.pyplot as plt

from search_engine.config import ROOT

RESULTS = ROOT / "results"
RED, BLUE, GREEN, PURPLE = "#C0392B", "#2980B9", "#27AE60", "#8E44AD"
INT = ("threads", "n_passages", "n_queries", "postings_per_query", "mismatches")
FLOAT = ("ms_per_query", "ms_per_query_best", "queries_per_s", "kernel_ms_per_query",
         "python_ms_per_query", "speedup_vs_1_thread")


def load(path):
    rows = []
    with open(path, encoding="utf-8") as f:
        for r in csv.DictReader(f):
            for k in INT:
                r[k] = int(float(r[k])) if r[k] != "" else None
            for k in FLOAT:
                r[k] = float(r[k]) if r[k] != "" else None
            rows.append(r)
    return rows


def series(rows, version, threads=None, field="ms_per_query"):
    pts = sorted((r["n_passages"], r[field]) for r in rows
                 if r["version"] == version and (threads is None or r["threads"] == threads))
    return [p[0] for p in pts], [p[1] for p in pts]


def size_label(n):
    if n >= 1e6:
        return f"{n / 1e6:.1f}M"
    if n >= 10000:
        return f"{n / 1000:.0f}k"
    return f"{n / 1000:g}k" if n >= 1000 else str(n)


def time_label(ms):
    if ms >= 60000:
        return f"{ms / 60000:.1f} min"
    if ms >= 1000:
        return f"{ms / 1000:.1f} s"
    return f"{ms:.2f} ms" if ms >= 1 else f"{ms * 1000:.0f} us"


def v0_slope(rows):
    """V0 reads every passage, so its time is proportional to the corpus size: ms = a * n."""
    xs, ys = series(rows, "v0_brute_force")
    return sum(x * y for x, y in zip(xs, ys)) / sum(x * x for x in xs) if xs else None


def fig_time_vs_size(rows, top, a):
    fig, ax = plt.subplots(figsize=(8, 5.2))
    x, y = series(rows, "v0_brute_force")
    if x:
        ax.plot(x, y, "o-", color=RED, label="V0 brute force (measured)")
        xmax = max(r["n_passages"] for r in rows)
        if xmax > x[-1]:
            ax.plot([x[-1], xmax], [a * x[-1], a * xmax], "--", color=RED, alpha=0.6,
                    label="V0 brute force (extrapolated, grows linearly)")
    x, y = series(rows, "v1_index")
    ax.plot(x, y, "s-", color=BLUE, label="V1 inverted index (NumPy)")
    x, y = series(rows, "v2_openmp", 1)
    ax.plot(x, y, "^-", color=GREEN, label="V2 C++ OpenMP, 1 thread")
    if top > 1:
        x, y = series(rows, "v2_openmp", top)
        ax.plot(x, y, "D-", color=PURPLE, label=f"V2 C++ OpenMP, {top} threads")
    ax.set_xscale("log"), ax.set_yscale("log")
    ax.set_xlabel("passages in the corpus"), ax.set_ylabel("time per query (ms, log scale)")
    ax.set_title("Time per query as the corpus grows (end to end)")
    ax.grid(True, which="both", alpha=0.25), ax.legend(fontsize=8.5)
    fig.tight_layout()
    path = RESULTS / "fig1_time_vs_size.png"
    fig.savefig(path, dpi=150), plt.close(fig)
    return path


def fig_development(rows, top, a):
    n = max(r["n_passages"] for r in rows)
    pick = lambda version, t: next(r["ms_per_query"] for r in rows
                                   if r["version"] == version and r["n_passages"] == n and r["threads"] == t)
    bars = []
    if a:
        bars.append(("V0  brute force\n(extrapolated)", a * n, RED, True))
    bars.append(("V1  inverted index\n(NumPy)", pick("v1_index", 1), BLUE, False))
    bars.append(("V2  C++ OpenMP\n1 thread", pick("v2_openmp", 1), GREEN, False))
    if top > 1:
        bars.append((f"V2  C++ OpenMP\n{top} threads", pick("v2_openmp", top), PURPLE, False))
    fig, ax = plt.subplots(figsize=(9, 4.6))
    base = bars[0][1]
    qps = [1000 / b[1] for b in bars]
    ypos = list(range(len(bars)))[::-1]
    ax.barh(ypos, qps, color=[b[2] for b in bars], hatch=None, edgecolor="black", linewidth=0.6)
    if a:
        ax.patches[0].set_hatch("//")
    ax.set_xscale("log"), ax.set_yticks(ypos), ax.set_yticklabels([b[0] for b in bars])
    ax.set_xlim(min(qps) / 3, max(qps) * 10 ** 2.4)             # room for the text on the right
    for yp, q, b in zip(ypos, qps, bars):
        gain = "baseline" if b is bars[0] and a else f"{base / b[1]:,.0f}x faster than V0"
        rate = f"{q:,.1f}" if q < 10 else f"{q:,.0f}"
        ax.text(q * 1.2, yp, f"{rate} queries/s\n{time_label(b[1])} per query | {gain}",
                va="center", fontsize=8.5)
    ax.set_xlabel("queries per second (log scale)")
    ax.set_title(f"Development of the engine, {n:,} passages")
    ax.grid(True, axis="x", which="both", alpha=0.25)
    fig.tight_layout()
    path = RESULTS / "fig2_development.png"
    fig.savefig(path, dpi=150), plt.close(fig)
    return path


def fig_thread_scaling(rows):
    threads = sorted({r["threads"] for r in rows if r["version"] == "v2_openmp"})
    if len(threads) < 2:
        return None
    sizes = sorted({r["n_passages"] for r in rows if r["version"] == "v2_openmp"})
    chosen = sorted({sizes[0], min(sizes, key=lambda s: abs(s - 100_000)),
                     min(sizes, key=lambda s: abs(s - 500_000)), sizes[-1]})
    fig, ax = plt.subplots(figsize=(7, 5))
    ax.plot(threads, threads, "k--", alpha=0.5, label="ideal (N threads = N times faster)")
    for s, color in zip(chosen, (GREEN, BLUE, PURPLE, RED)):
        pts = sorted((r["threads"], r["speedup_vs_1_thread"]) for r in rows
                     if r["version"] == "v2_openmp" and r["n_passages"] == s)
        ax.plot([p[0] for p in pts], [p[1] for p in pts], "o-", color=color, label=f"{s:,} passages")
    ax.set_xticks(threads)
    ax.set_xlabel("threads"), ax.set_ylabel("speedup of the C++ kernel vs 1 thread")
    ax.set_title("Thread scaling (kernel only, median of same-round pairs)")
    ax.grid(True, alpha=0.25), ax.legend(fontsize=8.5)
    fig.tight_layout()
    path = RESULTS / "fig3_thread_scaling.png"
    fig.savefig(path, dpi=150), plt.close(fig)
    return path


def fig_where_time_goes(rows, top):
    pts = sorted((r["n_passages"], r["python_ms_per_query"], r["kernel_ms_per_query"]) for r in rows
                 if r["version"] == "v2_openmp" and r["threads"] == top)
    fig, ax = plt.subplots(figsize=(8, 4.8))
    xs = range(len(pts))
    ax.bar(xs, [p[1] for p in pts], color="#E67E22", label="Python: analysis of the query (1 core)")
    ax.bar(xs, [p[2] for p in pts], bottom=[p[1] for p in pts], color=PURPLE,
           label=f"C++ kernel ({top} threads)")
    for x, p in zip(xs, pts):
        ax.text(x, p[1] + p[2], f"{p[1] / (p[1] + p[2]):.0%}\nPython", ha="center", va="bottom", fontsize=8)
    ax.set_xticks(list(xs)), ax.set_xticklabels([size_label(p[0]) for p in pts])
    ax.set_xlabel("passages in the corpus"), ax.set_ylabel("time per query (ms)")
    ax.set_title(f"Where the time goes in V2 ({top} threads)")
    ax.legend(fontsize=8.5), ax.grid(True, axis="y", alpha=0.25)
    ax.set_ylim(0, max(p[1] + p[2] for p in pts) * 1.2)
    fig.tight_layout()
    path = RESULTS / "fig4_where_time_goes.png"
    fig.savefig(path, dpi=150), plt.close(fig)
    return path


def main():
    path = RESULTS / "versions.csv"
    if not path.exists():
        raise SystemExit(f"{path} not found. Run benchmarks/bench_versions.py first.")
    rows = load(path)
    top = max(r["threads"] for r in rows if r["version"] == "v2_openmp")
    a = v0_slope(rows)
    if a:
        print(f"V0 costs about {a:.2f} s per 1,000 passages "
              f"(about {time_label(a * max(r['n_passages'] for r in rows))} per query on the full corpus)")
    figures = [fig_time_vs_size(rows, top, a), fig_development(rows, top, a),
               fig_thread_scaling(rows), fig_where_time_goes(rows, top)]
    for f in figures:
        if f:
            print("saved", f)


if __name__ == "__main__":
    main()