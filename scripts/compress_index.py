"""Compress the index with delta encoding + VarInt.
The original index (index_dir) is only read, never modified."""
import time

from search_engine.compression import compress_index
from search_engine.config import ROOT, load_config


def main(lang="en"):
    ds_cfg = load_config()["datasets"][lang]
    src = ROOT / ds_cfg["index_dir"]
    dst = ROOT / ds_cfg["compressed_index_dir"]

    start = time.perf_counter()
    meta = compress_index(src, dst)
    print(f"compression time : {time.perf_counter() - start:.1f} s")
    print(f"postings         : {meta['n_postings']}")
    print(f"doc_ids bytes    : {meta['doc_bytes'] / 1e6:.1f} MB")
    print(f"tfs bytes        : {meta['tf_bytes'] / 1e6:.1f} MB")
    print(f"original kept in : {src}")
    print(f"compressed in    : {dst}")


if __name__ == "__main__":
    main()
