import heapq
from collections import Counter

from search_engine.analyze import analyze
from search_engine.bm25 import idf, term_score


def search(query, docs, k=10, k1=1.2, b=0.75):
    """V0: scan every document at query time. Returns [(doc_id, score), ...]."""
    terms = set(analyze(query))              # distinct query terms
    if not terms or not docs:
        return []

    # Pass 1: analyze every document, collect lengths, term counts and df
    n_docs = len(docs)
    lengths = []
    counts = []                              # per document: {term: tf} for query terms
    df = Counter()
    for text in docs:
        tokens = analyze(text)
        lengths.append(len(tokens))
        tf = {t: c for t, c in Counter(tokens).items() if t in terms}
        counts.append(tf)
        df.update(tf.keys())

    avg_len = sum(lengths) / n_docs
    if avg_len == 0:
        return []
    idf_of = {t: idf(n_docs, df[t]) for t in df}

    # Pass 2: score the documents that contain at least one query term
    scores = []
    for doc_id, tf in enumerate(counts):
        if not tf:
            continue
        score = sum(term_score(c, lengths[doc_id], avg_len, idf_of[t], k1, b)
                    for t, c in sorted(tf.items()))
        scores.append((doc_id, score))

    # Top-k with the tie rule: higher score first, then lower doc ID first
    return heapq.nsmallest(k, scores, key=lambda x: (-x[1], x[0]))