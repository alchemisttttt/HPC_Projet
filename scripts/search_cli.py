import time

from datasets import load_from_disk

from search_engine.config import ROOT, load_config
from search_engine.engine import search
from search_engine.index_io import load_index

cfg = load_config()
ds_cfg = cfg["datasets"]["en"]
k1, b = cfg["bm25"]["k1"], cfg["bm25"]["b"]

index = load_index(ROOT / ds_cfg["index_dir"], mmap=True)   # read from disk on demand
passages = load_from_disk(str(ROOT / ds_cfg["passages_dir"]))
print(f"Index loaded: {index.n_docs} passages. Type a query, or press Enter to quit.")

while True:
    query = input("\nsearch> ").strip()
    if not query:
        break
    start = time.perf_counter()
    results = search(query, index, k=10, k1=k1, b=b)
    elapsed = (time.perf_counter() - start) * 1000
    print(f"{len(results)} results in {elapsed:.2f} ms")
    for rank, (doc_id, score) in enumerate(results, 1):
        row = passages[doc_id]
        print(f"{rank:>2}. {score:6.2f}  [{row['title']}]  {row['text'][:110]}...")
