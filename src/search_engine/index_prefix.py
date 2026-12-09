"""A smaller index made from the first n_docs passages of a bigger one (no re-analysis)."""
import numpy as np

from search_engine.bm25 import idf
from search_engine.index_build import Index


def prefix_index(index, n_docs):
    """The index you would get by building only the first n_docs passages.

    Postings of one term are sorted by doc ID, so keeping the postings with doc_id < n_docs
    keeps every list sorted. Terms that no longer occur are removed, and term IDs are
    renumbered in the same alphabetical order a fresh build would give.
    """
    if n_docs >= index.n_docs:
        return index
    keep = index.doc_ids < n_docs                          # postings of the first n_docs passages
    # postings kept per term. reduceat needs no extra array the size of doc_ids
    # (a cumsum would take 2 GB on a 515M-posting index); empty lists are set to 0.
    starts = index.offsets[:-1]
    if len(keep):
        new_df = np.add.reduceat(keep, np.minimum(starts, len(keep) - 1), dtype=np.int64)
        new_df[starts == index.offsets[1:]] = 0
    else:
        new_df = np.zeros(len(starts), dtype=np.int64)
    kept = np.flatnonzero(new_df > 0)                      # terms that still occur
    terms = list(index.lexicon)                            # term-ID order (alphabetical)
    lexicon = {terms[t]: i for i, t in enumerate(kept)}
    offsets = np.zeros(len(kept) + 1, dtype=np.int64)
    np.cumsum(new_df[kept], out=offsets[1:])
    doc_len = np.array(index.doc_len[:n_docs])
    avg_len = float(doc_len.sum(dtype=np.int64)) / n_docs
    idf_values = np.array([idf(n_docs, int(d)) for d in new_df[kept]], dtype=np.float64)
    return Index(lexicon, offsets, index.doc_ids[keep], index.tfs[keep], doc_len,
                 idf_values, avg_len, index.analyzer_id)