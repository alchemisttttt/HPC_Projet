import json
from pathlib import Path

import numpy as np

from search_engine.analyze import ANALYZER_ID
from search_engine.index_build import Index

ARRAYS = ("doc_ids", "tfs", "offsets", "doc_len", "idf")


def save_index(index, directory, skip=()):
    """Save an index. Arrays named in `skip` are assumed to be already on disk."""
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    for name in ARRAYS:
        if name not in skip:
            np.save(directory / f"{name}.npy", getattr(index, name))
    with open(directory / "lexicon.json", "w", encoding="utf-8") as f:
        json.dump(index.lexicon, f, ensure_ascii=False)
    meta = {
        "analyzer_id": index.analyzer_id,
        "n_docs": index.n_docs,
        "avg_len": index.avg_len,
        "n_terms": len(index.lexicon),
        "n_postings": int(len(index.doc_ids)),
    }
    with open(directory / "meta.json", "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2)


def load_index(directory, mmap=False):
    directory = Path(directory)
    with open(directory / "meta.json", encoding="utf-8") as f:
        meta = json.load(f)
    if meta["analyzer_id"] != ANALYZER_ID:
        raise ValueError(f"Index built with analyzer {meta['analyzer_id']!r}, "
                         f"but the code uses {ANALYZER_ID!r}. Rebuild the index.")
    with open(directory / "lexicon.json", encoding="utf-8") as f:
        lexicon = json.load(f)
    mode = "r" if mmap else None
    arrays = {name: np.load(directory / f"{name}.npy", mmap_mode=mode) for name in ARRAYS}
    return Index(lexicon=lexicon, avg_len=meta["avg_len"],
                 analyzer_id=meta["analyzer_id"], **arrays)