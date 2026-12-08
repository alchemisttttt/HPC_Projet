from collections import Counter
from dataclasses import dataclass

import numpy as np
from tqdm import tqdm

from search_engine.analyze import ANALYZER_ID, analyze
from search_engine.bm25 import idf


@dataclass
class Index:
    lexicon: dict          # term -> term ID (IDs follow alphabetical order)
    offsets: np.ndarray    # posting list of term t = positions offsets[t] to offsets[t+1]
    doc_ids: np.ndarray    # all posting lists glued together, each one sorted
    tfs: np.ndarray        # term frequencies, same length as doc_ids
    doc_len: np.ndarray    # number of terms in each passage
    idf: np.ndarray        # IDF of each term
    avg_len: float
    analyzer_id: str

    @property
    def n_docs(self):
        return len(self.doc_len)

    def postings(self, t):
        """Posting list of term ID t -> (doc_ids, tfs)."""
        start, end = self.offsets[t], self.offsets[t + 1]
        return self.doc_ids[start:end], self.tfs[start:end]


def build_index(docs, progress=False):
    n_docs = len(docs)
    doc_len = np.zeros(n_docs, dtype=np.int32)
    postings = {}                                  # term -> ([doc IDs], [tfs])

    for doc_id, text in enumerate(tqdm(docs, desc="Analyzing") if progress else docs):
        tokens = analyze(text)
        doc_len[doc_id] = len(tokens)
        for term, tf in Counter(tokens).items():
            entry = postings.get(term)
            if entry is None:
                entry = postings[term] = ([], [])
            entry[0].append(doc_id)                # passages arrive in ID order,
            entry[1].append(tf)                    # so every list is already sorted

    terms = sorted(postings)
    lexicon = {term: t for t, term in enumerate(terms)}
    df = np.array([len(postings[term][0]) for term in terms], dtype=np.int64)
    offsets = np.zeros(len(terms) + 1, dtype=np.int64)
    np.cumsum(df, out=offsets[1:])

    doc_ids = np.empty(offsets[-1], dtype=np.int32)
    tfs = np.empty(offsets[-1], dtype=np.int32)
    for t, term in enumerate(terms):
        ids, freqs = postings[term]
        doc_ids[offsets[t]:offsets[t + 1]] = ids
        tfs[offsets[t]:offsets[t + 1]] = freqs
    del postings                                   # free the heavy dictionary

    avg_len = float(doc_len.sum(dtype=np.int64)) / n_docs if n_docs else 0.0
    idf_values = np.array([idf(n_docs, int(d)) for d in df], dtype=np.float64)
    return Index(lexicon, offsets, doc_ids, tfs, doc_len, idf_values, avg_len, ANALYZER_ID)