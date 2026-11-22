import numpy as np

from search_engine.analyze import analyze
from search_engine.topk import top_k


def search(query, index, k=10, k1=1.2, b=0.75):
    """V1: sequential search with the inverted index. Returns [(doc_id, score), ...]."""
    if index.n_docs == 0 or index.avg_len == 0:
        return []
    scores = np.zeros(index.n_docs, dtype=np.float64)
    for term in sorted(set(analyze(query))):       # distinct terms, fixed order
        t = index.lexicon.get(term)
        if t is None:                              # unknown word: skipped
            continue
        start, end = index.offsets[t], index.offsets[t + 1]
        ids = index.doc_ids[start:end]             # this term's posting list
        tf = index.tfs[start:end].astype(np.float64)
        length_factor = 1 - b + b * index.doc_len[ids] / index.avg_len
        scores[ids] += index.idf[t] * tf * (k1 + 1) / (tf + k1 * length_factor)
    return top_k(scores, k)