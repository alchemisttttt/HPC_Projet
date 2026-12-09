"""Search logic behind the web UI: caches, reset, admin stats, user search.
Kept apart from the HTTP server so it can be tested on a small index."""
import html
import re
import time

from search_engine.analyze import analyze
from search_engine.cache import make_cache
from search_engine.cached_index import CachedIndex
from search_engine.engine import search


def native_scorer_available():
    """True if the C++/OpenMP library (native/score.dll or libscore.so) can be used."""
    try:
        from search_engine import parallel_cpu
        return parallel_cpu.library_available() and hasattr(parallel_cpu.load_library(),
                                                             "score_query")
    except OSError:
        return False


def make_scorer(kind="auto"):
    """BM25 scoring function search(query, index, k, k1, b) -> [(doc_id, score)].
    native: C++ + OpenMP, one query on all cores (V4); numpy: engine.search (V1);
    auto: native if the library is built, else numpy. Both give the same results."""
    if kind not in ("auto", "native", "numpy"):
        raise ValueError(f"unknown scorer {kind!r}")
    if kind == "numpy" or (kind == "auto" and not native_scorer_available()):
        return "numpy", search
    from search_engine import parallel_cpu
    parallel_cpu.load_library()                       # fails now if native was forced
    name = f"native ({parallel_cpu.default_threads()} threads)"
    return name, parallel_cpu.search_one

CASES = {"C0": "Sans cache", "C1": "LRU classique",
         "C2": "Segmented LRU", "C3": "W-TinyLFU"}
INDEX_NAMES = {"original": "Original", "compressed": "Compressé"}
WORD = re.compile(r"\w+", re.UNICODE)
USER_PAGE = 10                 # results per page
USER_MAX_PAGES = 5


def highlight(text, terms):
    """HTML-escape the text and wrap the words that match a query term in <mark>."""
    out, last = [], 0
    for m in WORD.finditer(text):
        out.append(html.escape(text[last:m.start()]))
        word = m.group()
        stems = analyze(word)
        out.append(f"<mark>{html.escape(word)}</mark>" if stems and stems[0] in terms
                   else html.escape(word))
        last = m.end()
    out.append(html.escape(text[last:]))
    return "".join(out)


IO_NAMES = {"direct": "Lecture directe (sans cache système)",
            "mmap": "mmap (avec cache système)"}


class SearchService:
    def __init__(self, io_modes, passages, capacity_mb=128, k1=1.2, b=0.75, user_io=None,
                 scorer="auto"):
        """io_modes: {mode: (original index, compressed index)}, e.g.
        {"direct": (...), "mmap": (...)}. The first mode is active at start."""
        self.io_modes = dict(io_modes)
        self.io_mode = next(iter(self.io_modes))
        self.indexes = {}
        self.passages = passages
        self.capacity = int(capacity_mb * 1e6)
        self.k1, self.b = k1, b
        self.scorer_name, self._score = make_scorer(scorer)
        self.caches = {}       # (index kind, case) -> CachedIndex: 8 separate caches
        self.stats = {}
        self.set_io(self.io_mode)
        # user search engine: compressed index + W-TinyLFU, its own cache,
        # not counted in the admin stats and not emptied by the admin reset
        user_io = user_io or self.io_mode
        self.user_index = CachedIndex(self.io_modes[user_io][1],
                                      make_cache("C3", self.capacity))

    def set_io(self, mode):
        """Switch the admin indexes to another disk-read mode (resets caches and stats)."""
        if mode not in self.io_modes:
            raise ValueError(f"unknown read mode {mode!r}")
        self.io_mode = mode
        original, compressed = self.io_modes[mode]
        self.indexes = {"original": original, "compressed": compressed}
        self.reset()

    def reset(self):
        """Admin reset: new empty cache for every (index, case) and no stats."""
        self.caches = {(kind, c): CachedIndex(idx, make_cache(c, self.capacity))
                       for kind, idx in self.indexes.items() for c in CASES}
        self.stats = {}

    def _rows(self, results, query, first_rank=1, with_score=True):
        qterms = set(analyze(query))
        rows = []
        for rank, (doc_id, score) in enumerate(results, first_rank):
            p = self.passages[doc_id]
            row = {"rank": rank, "title": p["title"], "html": highlight(p["text"], qterms)}
            if with_score:
                row.update(doc_id=int(doc_id), score=round(score, 3))
            rows.append(row)
        return rows

    def admin_search(self, query, index_kind, case, k=10):
        idx = self.caches[index_kind, case]
        idx.reset_timers()
        cache = idx.cache
        label = f"{INDEX_NAMES[index_kind]} · {case} {CASES[case]}"
        h0, m0 = cache.stats.hits, cache.stats.misses

        start = time.perf_counter()
        results = self._score(query, idx, k=k, k1=self.k1, b=self.b)
        time_ms = (time.perf_counter() - start) * 1000

        # time to get the lists that were not in cache:
        # decoding for the compressed index, reading from disk for the original one
        decode_ms = idx.decode_time * 1000
        hits = cache.stats.hits - h0
        terms = cache.stats.hits + cache.stats.misses - h0 - m0

        s = self.stats.setdefault(label, {"label": label, "n": 0, "time": 0.0, "decode": 0.0,
                                          "hits": 0, "terms": 0, "cached": case != "C0"})
        s["n"] += 1
        s["time"] += time_ms
        s["decode"] += decode_ms
        s["hits"] += hits
        s["terms"] += terms

        return {"label": label, "index": index_kind, "io": self.io_mode,
                "scorer": self.scorer_name,
                "time_ms": round(time_ms, 2),
                "decode_ms": round(decode_ms, 2), "hits": hits, "terms": terms,
                "cache_mb": round(cache.used / 1e6, 1), "results": self._rows(results, query)}

    def user_search(self, query, page=1):
        page = min(max(int(page), 1), USER_MAX_PAGES)
        start = time.perf_counter()
        results = self._score(query, self.user_index, k=page * USER_PAGE + 1,
                              k1=self.k1, b=self.b)
        time_ms = (time.perf_counter() - start) * 1000
        has_more = len(results) > page * USER_PAGE and page < USER_MAX_PAGES
        shown = results[(page - 1) * USER_PAGE:page * USER_PAGE]
        return {"time_ms": round(time_ms, 1), "page": page, "has_more": has_more,
                "results": self._rows(shown, query, (page - 1) * USER_PAGE + 1, with_score=False)}

    def stats_rows(self):
        return [{"label": s["label"], "n": s["n"],
                 "mean_ms": round(s["time"] / s["n"], 2),
                 "mean_decode_ms": round(s["decode"] / s["n"], 2),
                 "hit_rate": (round(100 * s["hits"] / s["terms"], 1)
                              if s["cached"] and s["terms"] else None)}
                for s in self.stats.values()]
