import time

import numpy as np

from search_engine.config import ROOT, load_config
from search_engine.index_blocks import build_index_blocked


def main(lang="en"):
    cfg = load_config()
    ds_cfg = cfg["datasets"][lang]
    idx_cfg = cfg.get("index", {})
    out_dir = ROOT / ds_cfg["index_dir"]

    start = time.perf_counter()
    index = build_index_blocked(
        ROOT / ds_cfg["passages_dir"], out_dir,
        block_size=idx_cfg.get("block_size", 250_000),
        n_workers=idx_cfg.get("n_workers"),
    )
    elapsed = time.perf_counter() - start

    size_mb = sum(a.nbytes for a in (index.doc_ids, index.tfs, index.offsets,
                                     index.doc_len, index.idf)) / 1e6
    print(f"build time     : {elapsed:.1f} s")
    print(f"passages (N)   : {index.n_docs}")
    print(f"distinct terms : {len(index.lexicon)}")
    print(f"postings       : {len(index.doc_ids)}")
    print(f"average length : {index.avg_len:.1f} terms")
    print(f"index size     : {size_mb:.1f} MB")

    # audit: terms found in the most passages (function words that slipped through?)
    df = np.diff(index.offsets)
    top = np.argpartition(-df, 30)[:30] if len(df) > 30 else np.arange(len(df))
    top = top[np.argsort(-df[top])]
    terms = {t: term for term, t in index.lexicon.items() if t in set(top.tolist())}
    print("30 most common terms:", [(terms[int(i)], int(df[i])) for i in top])
    print("longest posting list:", int(df.max()), "passages")
    print("saved to", out_dir)


if __name__ == "__main__":
    main()
