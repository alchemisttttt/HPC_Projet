import time

import numpy as np
from datasets import load_from_disk

from search_engine.config import ROOT, load_config
from search_engine.index_build import build_index
from search_engine.index_io import save_index


def main(lang="en"):
    cfg = load_config()
    ds_cfg = cfg["datasets"][lang]
    ds = load_from_disk(str(ROOT / ds_cfg["passages_dir"]))

    start = time.perf_counter()
    index = build_index(ds["text"], progress=True)
    elapsed = time.perf_counter() - start

    size_mb = sum(a.nbytes for a in (index.doc_ids, index.tfs, index.offsets,
                                     index.doc_len, index.idf)) / 1e6
    print(f"build time     : {elapsed:.1f} s")
    print(f"passages (N)   : {index.n_docs}")
    print(f"distinct terms : {len(index.lexicon)}")
    print(f"postings       : {len(index.doc_ids)}")
    print(f"average length : {index.avg_len:.1f} terms")
    print(f"arrays in RAM  : {size_mb:.1f} MB")

    # audit: terms found in the most passages (function words that slipped through?)
    df = np.diff(index.offsets)
    terms = list(index.lexicon)
    top = np.argsort(-df)[:30]
    print("30 most common terms:", [(terms[i], int(df[i])) for i in top])
    print("longest posting list:", int(df.max()), "passages")

    out_dir = ROOT / ds_cfg["index_dir"]
    save_index(index, out_dir)
    print("saved to", out_dir)


if __name__ == "__main__":
    main()