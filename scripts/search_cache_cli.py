"""Search the compressed index and compare the 4 cache cases.

You type a query, you choose a case (C0, C1, C2, C3), you get the results
and the time. Every search is recorded; when you quit, a summary per case
is printed and saved to results/cache_session.csv.

    C0  no cache   C1  classic LRU   C2  Segmented LRU   C3  W-TinyLFU
"""
import csv
import time

from datasets import load_from_disk

from search_engine.cache import make_cache
from search_engine.cached_index import CachedIndex
from search_engine.compression import load_compressed_index
from search_engine.config import ROOT, load_config
from search_engine.engine import search

CASES = {"0": "C0", "1": "C1", "2": "C2", "3": "C3"}
NAMES = {"C0": "Sans cache", "C1": "LRU classique",
         "C2": "Segmented LRU", "C3": "W-TinyLFU"}

cfg = load_config()
ds_cfg = cfg["datasets"]["en"]
k1, b = cfg["bm25"]["k1"], cfg["bm25"]["b"]
capacity_mb = cfg.get("cache", {}).get("capacity_mb", 128)

print("Chargement de l'index compressé...")
compressed = load_compressed_index(ROOT / ds_cfg["compressed_index_dir"])
passages = load_from_disk(str(ROOT / ds_cfg["passages_dir"]))

# one cache per case; each one keeps its content during the whole session
indexes = {c: CachedIndex(compressed, make_cache(c, capacity_mb * 1e6)) for c in NAMES}
log = []                                            # one row per search

print(f"Prêt : {compressed.n_docs} passages, cache de {capacity_mb} Mo par cas.")


def run(query, case):
    cidx = indexes[case]
    stats = cidx.cache.stats
    hits0, misses0 = stats.hits, stats.misses
    cidx.reset_timers()

    start = time.perf_counter()
    results = search(query, cidx, k=10, k1=k1, b=b)
    total_ms = (time.perf_counter() - start) * 1000

    hits, misses = stats.hits - hits0, stats.misses - misses0
    log.append({"query": query, "case": case, "time_ms": round(total_ms, 2),
                "decode_ms": round(cidx.decode_time * 1000, 2),
                "terms_from_cache": hits, "terms_decoded": misses})
    print(f"\n[{case} {NAMES[case]}]  {total_ms:.1f} ms   "
          f"(décodage {cidx.decode_time * 1000:.1f} ms, "
          f"termes en cache {hits}/{hits + misses})")
    return results


while True:
    query = input("\nRequête (Entrée pour terminer) > ").strip().lstrip("﻿")
    if not query:
        break
    choice = input("Cas : 0=Sans cache  1=LRU  2=SLRU  3=W-TinyLFU  t=tous > ").strip().lower()
    cases = list(NAMES) if choice == "t" else [CASES[choice]] if choice in CASES else None
    if cases is None:
        print("Choix invalide.")
        continue

    for case in cases:
        results = run(query, case)
    for rank, (doc_id, score) in enumerate(results, 1):
        row = passages[doc_id]
        print(f"  {rank:>2}. {score:6.2f}  [{row['title']}]  {row['text'][:90]}...")

# ---- summary ----
if log:
    print("\n" + "=" * 72)
    print(f"{'Cas':22}{'recherches':>11}{'temps moyen':>14}{'décodage moyen':>17}{'hit %':>8}")
    for case, name in NAMES.items():
        rows = [r for r in log if r["case"] == case]
        if not rows:
            continue
        n = len(rows)
        hits = sum(r["terms_from_cache"] for r in rows)
        total = hits + sum(r["terms_decoded"] for r in rows)
        print(f"{case + ' ' + name:22}{n:>11}"
              f"{sum(r['time_ms'] for r in rows) / n:>11.1f} ms"
              f"{sum(r['decode_ms'] for r in rows) / n:>14.1f} ms"
              f"{(hits / total * 100 if total else 0):>7.1f}%")
    print("=" * 72)

    out = ROOT / "results" / "cache_session.csv"
    out.parent.mkdir(exist_ok=True)
    with open(out, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(log[0]))
        w.writeheader()
        w.writerows(log)
    print(f"Détail de chaque recherche enregistré dans {out}")
