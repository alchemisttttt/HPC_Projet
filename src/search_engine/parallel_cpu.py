"""V2: parallel search with OpenMP (C++ kernel in native/score.cpp).

Python analyzes the queries (one core). One C++ call then scores the whole batch
on several cores and returns the top-k of every query.
"""
import ctypes
import sys

import numpy as np
from numpy.ctypeslib import ndpointer

from search_engine.analyze import analyze
from search_engine.config import ROOT

_LIB_FILES = {"win32": "score.dll", "darwin": "libscore.dylib"}   # default: libscore.so
_lib = None


def library_path():
    return ROOT / "native" / _LIB_FILES.get(sys.platform, "libscore.so")


def library_available():
    return library_path().exists()


def _arr(dtype, writeable=False):
    flags = "C_CONTIGUOUS,WRITEABLE" if writeable else "C_CONTIGUOUS"
    return ndpointer(dtype=dtype, flags=flags)       # a wrong dtype raises an error


def load_library():
    """Load the compiled library once. Run native/build.bat or build.sh first."""
    global _lib
    if _lib is None:
        path = library_path()
        if not path.exists():
            raise FileNotFoundError(f"{path} not found. Build it with native/build.bat "
                                    f"(Windows, MSVC) or native/build.sh (Linux).")
        lib = ctypes.CDLL(str(path))
        lib.compiled_with_openmp.restype = ctypes.c_int32
        lib.default_threads.restype = ctypes.c_int32
        lib.score_batch.restype = None
        lib.score_batch.argtypes = [
            _arr(np.int32), _arr(np.int32), _arr(np.int64),            # doc_ids, tfs, offsets
            _arr(np.int32), _arr(np.float64),                          # doc_len, idf
            ctypes.c_int64, ctypes.c_double, ctypes.c_double, ctypes.c_double,
            _arr(np.int32), _arr(np.int64), ctypes.c_int64,            # q_terms, q_offsets, n
            ctypes.c_int32, ctypes.c_int32,                            # k, n_threads
            _arr(np.int32, True), _arr(np.float64, True),              # out_ids, out_scores
        ]
        _lib = lib
    return _lib


def has_openmp():
    return bool(load_library().compiled_with_openmp())


def default_threads():
    return int(load_library().default_threads())


def prepare_queries(queries, index):
    """Python part (one core): analyze each query and look up its term IDs.

    Returns (q_terms, q_offsets). Query q uses q_terms[q_offsets[q]:q_offsets[q+1]].
    Term IDs follow alphabetical order, so sorting the IDs gives the same order
    as engine.py, which sorts the terms. Unknown words are dropped.
    """
    lexicon = index.lexicon
    flat, offsets = [], [0]
    for query in queries:
        ids = sorted({lexicon[t] for t in analyze(query) if t in lexicon})
        flat.extend(ids)
        offsets.append(len(flat))
    return np.array(flat, dtype=np.int32), np.array(offsets, dtype=np.int64)


def score_prepared(q_terms, q_offsets, index, k=10, k1=1.2, b=0.75, n_threads=None):
    """C++ part (several cores). Returns (ids, scores), two arrays of shape (n_queries, k).
    Rows with fewer than k results are padded with -1 and 0.0."""
    lib = load_library()
    n_queries = len(q_offsets) - 1
    if n_threads is None:
        n_threads = default_threads()
    out_ids = np.empty((n_queries, k), dtype=np.int32)
    out_scores = np.empty((n_queries, k), dtype=np.float64)
    if n_queries == 0 or index.n_docs == 0 or index.avg_len == 0 or k <= 0:
        out_ids.fill(-1)
        out_scores.fill(0.0)
        return out_ids, out_scores
    lib.score_batch(index.doc_ids, index.tfs, index.offsets, index.doc_len, index.idf,
                    index.n_docs, float(index.avg_len), float(k1), float(b),
                    q_terms, q_offsets, n_queries,
                    k, n_threads, out_ids, out_scores)
    return out_ids, out_scores


def to_results(out_ids, out_scores):
    """Convert the output arrays to [[(doc_id, score), ...], ...] like engine.search."""
    results = []
    for ids, scores in zip(out_ids, out_scores):
        n = int(np.count_nonzero(ids >= 0))          # the -1 padding is at the end
        results.append([(int(i), float(s)) for i, s in zip(ids[:n], scores[:n])])
    return results


def search_batch(queries, index, k=10, k1=1.2, b=0.75, n_threads=None):
    """Same results as [engine.search(q, index, k) for q in queries], computed in parallel."""
    q_terms, q_offsets = prepare_queries(queries, index)
    return to_results(*score_prepared(q_terms, q_offsets, index, k, k1, b, n_threads))