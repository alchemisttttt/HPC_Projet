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

# V3 cache blocking: documents are scored by blocks of this many docs, so the
# scores array of a thread (8 bytes per doc = 256 KB) stays in its L2 cache.
# block_size=0 selects the V2 kernel (one scores array of n_docs per thread).
DEFAULT_BLOCK = 32768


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
            _arr(np.int32), _arr(np.uint16), _arr(np.int64),           # doc_ids, tfs (uint16), offsets
            _arr(np.int32), _arr(np.float64),                          # doc_len, idf
            ctypes.c_int64, ctypes.c_double, ctypes.c_double, ctypes.c_double,
            _arr(np.int32), _arr(np.int64), ctypes.c_int64,            # q_terms, q_offsets, n
            ctypes.c_int32, ctypes.c_int32,                            # k, n_threads
            _arr(np.int32, True), _arr(np.float64, True),              # out_ids, out_scores
        ]
        lib.score_batch_blocked.restype = None
        lib.score_batch_blocked.argtypes = (lib.score_batch.argtypes[:14] + [ctypes.c_int64]
                                            + lib.score_batch.argtypes[14:])   # + block_size
        if hasattr(lib, "score_query"):
            lib.score_query.restype = ctypes.c_int32
            lib.score_query.argtypes = [
                ctypes.c_int32, ctypes.c_void_p, ctypes.c_void_p,          # n_terms, docs, tfs
                _arr(np.int32), _arr(np.int64), _arr(np.float64),          # tf_bytes, len, idf
                _arr(np.int32), ctypes.c_int64, ctypes.c_double,           # doc_len, n_docs, avg_len
                ctypes.c_double, ctypes.c_double,                          # k1, b
                ctypes.c_int32, ctypes.c_int32, ctypes.c_int64,            # k, n_threads, block
                ctypes.c_int64,                                            # min_parallel_postings
                _arr(np.int32, True), _arr(np.float64, True),              # out_ids, out_scores
            ]
        _lib = lib
    return _lib


_tfs_cache = {}   # id(index.tfs) -> (original array, uint16 copy)


def _tfs_uint16(index):
    """The kernel reads term frequencies as uint16 (half the memory traffic of int32).
    Indexes saved on disk already use uint16; a fresh build_index() gives int32, which
    is converted once and cached."""
    tfs = index.tfs
    if tfs.dtype == np.uint16:
        return tfs
    hit = _tfs_cache.get(id(tfs))
    if hit is not None and hit[0] is tfs:
        return hit[1]
    if len(tfs) and int(tfs.max()) > np.iinfo(np.uint16).max:
        raise ValueError("a term frequency does not fit in uint16")
    converted = np.ascontiguousarray(tfs, dtype=np.uint16)
    _tfs_cache.clear()                       # keep only the last index
    _tfs_cache[id(tfs)] = (tfs, converted)
    return converted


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


def score_prepared(q_terms, q_offsets, index, k=10, k1=1.2, b=0.75, n_threads=None,
                   block_size=None):
    """C++ part (several cores). Returns (ids, scores), two arrays of shape (n_queries, k).
    Rows with fewer than k results are padded with -1 and 0.0.
    block_size: None = DEFAULT_BLOCK (V3, cache blocking), 0 = V2 kernel."""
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
    if block_size is None:
        block_size = DEFAULT_BLOCK
    common = (index.doc_ids, _tfs_uint16(index), index.offsets, index.doc_len, index.idf,
              index.n_docs, float(index.avg_len), float(k1), float(b),
              q_terms, q_offsets, n_queries, k, n_threads)
    if block_size > 0:
        lib.score_batch_blocked(*common, block_size, out_ids, out_scores)
    else:
        lib.score_batch(*common, out_ids, out_scores)
    return out_ids, out_scores


def to_results(out_ids, out_scores):
    """Convert the output arrays to [[(doc_id, score), ...], ...] like engine.search."""
    results = []
    for ids, scores in zip(out_ids, out_scores):
        n = int(np.count_nonzero(ids >= 0))          # the -1 padding is at the end
        results.append([(int(i), float(s)) for i, s in zip(ids[:n], scores[:n])])
    return results


def search_batch(queries, index, k=10, k1=1.2, b=0.75, n_threads=None, block_size=None):
    """Same results as [engine.search(q, index, k) for q in queries], computed in parallel."""
    q_terms, q_offsets = prepare_queries(queries, index)
    return to_results(*score_prepared(q_terms, q_offsets, index, k, k1, b, n_threads,
                                      block_size))

_doc_len_cache = {}   # id(doc_len) -> (original, contiguous int32 copy or the same array)


def _doc_len_int32(index):
    doc_len = index.doc_len
    hit = _doc_len_cache.get(id(doc_len))
    if hit is not None and hit[0] is doc_len:
        return hit[1]
    arr = np.ascontiguousarray(doc_len, dtype=np.int32)
    _doc_len_cache[id(doc_len)] = (doc_len, arr)
    return arr


def _tf_compact(tfs):
    """uint8 or uint16 tfs, as the kernel reads them (no copy if already compact)."""
    tfs = np.asarray(tfs)
    if tfs.dtype in (np.uint8, np.uint16):
        return np.ascontiguousarray(tfs)
    top = int(tfs.max(initial=0))
    if top > np.iinfo(np.uint16).max:
        raise ValueError("a term frequency does not fit in uint16")
    return np.ascontiguousarray(tfs, dtype=np.uint8 if top < 256 else np.uint16)


# below this many postings a query is scored on one thread (starting threads costs more)
MIN_PARALLEL_POSTINGS = 20000


def search_one(query, index, k=10, k1=1.2, b=0.75, n_threads=None, block_size=None,
               min_parallel_postings=MIN_PARALLEL_POSTINGS):
    """V4: one query scored on several cores. Same results as engine.search(query, index, k).

    Works with any index that has lexicon, idf, doc_len, n_docs, avg_len and
    postings(t): Index, CompressedIndex or the server's CachedIndex. The posting
    lists are fetched exactly like engine.search does (same calls, same order),
    so caches see the same traffic; only the scoring moves to C++.
    """
    if index.n_docs == 0 or index.avg_len == 0 or k <= 0:
        return []
    lists, idfs = [], []
    for term in sorted(set(analyze(query))):          # distinct terms, V1 order
        t = index.lexicon.get(term)
        if t is None:
            continue
        ids, tfs = index.postings(t)
        if len(ids) == 0:
            continue
        lists.append((np.ascontiguousarray(ids, dtype=np.int32), _tf_compact(tfs)))
        idfs.append(float(index.idf[t]))
    if not lists:
        return []

    lib = load_library()
    n = len(lists)
    docs = (ctypes.c_void_p * n)(*[ids.ctypes.data for ids, _ in lists])
    tf_ptrs = (ctypes.c_void_p * n)(*[tfs.ctypes.data for _, tfs in lists])
    tf_bytes = np.array([tfs.itemsize for _, tfs in lists], dtype=np.int32)
    lengths = np.array([len(ids) for ids, _ in lists], dtype=np.int64)
    out_ids = np.empty(k, dtype=np.int32)
    out_scores = np.empty(k, dtype=np.float64)
    got = lib.score_query(n, docs, tf_ptrs, tf_bytes, lengths, np.array(idfs),
                          _doc_len_int32(index), int(index.n_docs), float(index.avg_len),
                          float(k1), float(b), int(k),
                          default_threads() if n_threads is None else int(n_threads),
                          DEFAULT_BLOCK if block_size is None else int(block_size),
                          int(min_parallel_postings),
                          out_ids, out_scores)
    return [(int(out_ids[j]), float(out_scores[j])) for j in range(got)]
