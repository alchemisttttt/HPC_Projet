"""Before / after comparison: uncompressed index vs delta+VarInt index.
1) disk size   2) exactness (every posting decoded and checked)   3) query speed"""
import time
from pathlib import Path

import numpy as np
from tqdm import tqdm

from search_engine.compression import (_chunks, delta_decode, load_compressed_index,
                                       varint_decode)
from search_engine.config import ROOT, load_config
from search_engine.engine import search
from search_engine.index_io import load_index

QUERIES = ["apollo moon landing", "world war history", "football season team",
           "river city bridge", "album music band", "quantum physics theory",
           "the united states of america", "french revolution napoleon"]
RUNS = 5


def size_mb(directory, names):
    return sum((Path(directory) / n).stat().st_size for n in names) / 1e6


def main(lang="en"):
    cfg = load_config()
    ds_cfg = cfg["datasets"][lang]
    k1, b = cfg["bm25"]["k1"], cfg["bm25"]["b"]
    src, dst = ROOT / ds_cfg["index_dir"], ROOT / ds_cfg["compressed_index_dir"]

    # ---- 1) sizes ----
    shared = ["lexicon.json", "doc_len.npy", "idf.npy", "meta.json"]
    before_post = size_mb(src, ["doc_ids.npy", "tfs.npy", "offsets.npy"])
    after_post = size_mb(dst, ["doc_bytes.bin", "tf_bytes.bin",
                               "doc_offsets.npy", "tf_offsets.npy"])
    before_all, after_all = before_post + size_mb(src, shared), after_post + size_mb(dst, shared)
    n_post = len(np.load(src / "doc_ids.npy", mmap_mode="r"))
    print("=== 1) Size on disk ===")
    print(f"{'':22}{'before':>12}{'after':>12}{'ratio':>8}")
    print(f"{'doc_ids':22}{size_mb(src, ['doc_ids.npy']):>10.1f}MB"
          f"{size_mb(dst, ['doc_bytes.bin']):>10.1f}MB"
          f"{size_mb(src, ['doc_ids.npy']) / size_mb(dst, ['doc_bytes.bin']):>7.2f}x")
    print(f"{'tfs':22}{size_mb(src, ['tfs.npy']):>10.1f}MB"
          f"{size_mb(dst, ['tf_bytes.bin']):>10.1f}MB"
          f"{size_mb(src, ['tfs.npy']) / size_mb(dst, ['tf_bytes.bin']):>7.2f}x")
    print(f"{'postings (+offsets)':22}{before_post:>10.1f}MB{after_post:>10.1f}MB"
          f"{before_post / after_post:>7.2f}x")
    print(f"{'whole index':22}{before_all:>10.1f}MB{after_all:>10.1f}MB"
          f"{before_all / after_all:>7.2f}x")
    print(f"bytes per doc_id : {size_mb(src, ['doc_ids.npy']) * 1e6 / n_post:.2f} -> "
          f"{size_mb(dst, ['doc_bytes.bin']) * 1e6 / n_post:.2f}")

    # ---- 2) exactness: decode everything and compare ----
    print("\n=== 2) Lossless check (all postings) ===")
    offsets = np.load(src / "offsets.npy")
    doc_ids = np.load(src / "doc_ids.npy", mmap_mode="r")
    tfs = np.load(src / "tfs.npy", mmap_mode="r")
    comp = load_compressed_index(dst, mmap=True)
    ok = True
    for t0, t1 in tqdm(list(_chunks(offsets, 20_000_000)), desc="Checking"):
        p0, p1 = int(offsets[t0]), int(offsets[t1])
        starts = offsets[t0:t1] - p0
        gaps = varint_decode(comp.doc_bytes[comp.doc_offsets[t0]:comp.doc_offsets[t1]])
        got_tf = varint_decode(comp.tf_bytes[comp.tf_offsets[t0]:comp.tf_offsets[t1]])
        if not (np.array_equal(delta_decode(gaps, starts), doc_ids[p0:p1])
                and np.array_equal(got_tf, tfs[p0:p1])):
            ok = False
            print(f"MISMATCH in terms {t0}..{t1}")
            break
    print("identical to the original:", ok)

    # ---- 3) query speed (both read from disk with mmap) ----
    print(f"\n=== 3) Query time (mean of {RUNS} runs, after warm-up) ===")
    orig = load_index(src, mmap=True)
    print(f"{'query':32}{'before':>10}{'after':>10}  same results")
    tot_b = tot_a = 0.0
    for q in QUERIES:
        timings = []
        for idx in (orig, comp):
            res = search(q, idx, k=10, k1=k1, b=b)      # warm-up (page cache)
            start = time.perf_counter()
            for _ in range(RUNS):
                search(q, idx, k=10, k1=k1, b=b)
            timings.append(((time.perf_counter() - start) / RUNS * 1000, res))
        (tb, rb), (ta, ra) = timings
        tot_b, tot_a = tot_b + tb, tot_a + ta
        same = [d for d, _ in rb] == [d for d, _ in ra]
        print(f"{q[:31]:32}{tb:>8.1f}ms{ta:>8.1f}ms  {same}")
    print(f"{'TOTAL':32}{tot_b:>8.1f}ms{tot_a:>8.1f}ms  (x{tot_a / tot_b:.2f})")


if __name__ == "__main__":
    main()
