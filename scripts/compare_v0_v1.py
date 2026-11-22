import time

from datasets import load_from_disk

from search_engine import brute_force
from search_engine.config import ROOT, load_config
from search_engine.engine import search
from search_engine.index_io import load_index

QUERY = "apollo moon landing"

cfg = load_config()
ds_cfg = cfg["datasets"]["en"]
k1, b = cfg["bm25"]["k1"], cfg["bm25"]["b"]
docs = load_from_disk(str(ROOT / ds_cfg["passages_dir"]))["text"]
index = load_index(ROOT / ds_cfg["index_dir"])

search(QUERY, index, k=10, k1=k1, b=b)                    # warm-up
runs = 20
start = time.perf_counter()
for _ in range(runs):
    v1 = search(QUERY, index, k=10, k1=k1, b=b)
t1 = (time.perf_counter() - start) / runs
print(f"V1 (index): {t1 * 1000:.2f} ms per query")

print(f"Running V0 on all {len(docs)} passages, this takes about a minute...")
start = time.perf_counter()
v0 = brute_force.search(QUERY, docs, k=10, k1=k1, b=b)
t0 = time.perf_counter() - start
print(f"V0 (scan) : {t0:.2f} s per query")

print(f"speedup of the index: {t0 / t1:.0f}x")
print("same doc IDs :", [d for d, _ in v0] == [d for d, _ in v1])
print("max score gap:", max(abs(a[1] - c[1]) for a, c in zip(v0, v1)))
for doc_id, score in v1[:5]:
    print(f"  {score:.3f}  [{docs[doc_id][:80]}]")