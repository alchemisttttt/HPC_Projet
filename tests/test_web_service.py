"""Checks of the web UI caches:
  - only the compressed index is used, read with direct I/O
  - C0 (no cache) never stores anything and decodes every list every time
  - the admin reset empties every cache
  - every (scorer, case) cache is separate, and the user cache is separate too
  - the OpenMP and NumPy scorers give the same results
"""
import json
import sys
import threading
import urllib.error
import urllib.request
from http.server import HTTPServer
from pathlib import Path

import pytest

from helpers import make_docs
from search_engine.compression import compress_index, load_compressed_index
from search_engine.index_build import build_index
from search_engine.index_io import save_index

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "app"))
import server  # noqa: E402
from service import CASES, SearchService, native_scorer_available  # noqa: E402

NATIVE = native_scorer_available()
SCORERS = ["openmp", "numpy"] if NATIVE else ["numpy"]
CACHED = ["C1", "C2", "C3"]
QUERY = "drone battery city"            # 3 known terms


class Counting:
    """Wraps an index and counts the posting lists really read/decoded."""

    def __init__(self, index):
        self._index = index
        self.calls = 0

    def __getattr__(self, name):
        return getattr(self._index, name)

    def postings(self, t):
        self.calls += 1
        return self._index.postings(t)


@pytest.fixture
def svc(tmp_path):
    docs = make_docs(n=300)
    save_index(build_index(docs), tmp_path / "orig")
    compress_index(tmp_path / "orig", tmp_path / "comp", progress=False)
    passages = [{"title": f"Doc {i}", "text": d} for i, d in enumerate(docs)]
    index = Counting(load_compressed_index(tmp_path / "comp", direct=True))
    return SearchService(index, passages, capacity_mb=1)


def all_cache_sizes(svc):
    return {key: len(ci.cache) for key, ci in svc.caches.items()}


# ---------------------------------------------------------------- scorers
def test_scorers_offered(svc):
    assert list(svc.scorers) == SCORERS
    assert svc.default_scorer == SCORERS[0]          # OpenMP by default when built


# ---------------------------------------------------------------- C0
@pytest.mark.parametrize("scorer", SCORERS)
def test_c0_never_uses_the_cache(svc, scorer):
    for i in range(1, 6):
        r = svc.admin_search(QUERY, scorer, "C0")
        assert r["terms"] == 3
        assert r["hits"] == 0                       # nothing ever comes from a cache
        assert r["cache_mb"] == 0
        assert svc.index.calls == 3 * i             # the 3 lists are decoded EVERY time
    cache = svc.caches[scorer, "C0"].cache
    assert len(cache) == 0 and cache.used == 0 and cache.stats.hits == 0
    assert svc.stats_rows()[0]["hit_rate"] is None  # shown as "–" in the admin table


@pytest.mark.parametrize("scorer", SCORERS)
@pytest.mark.parametrize("case", CACHED)
def test_cached_cases_decode_only_once(svc, scorer, case):
    first = svc.admin_search(QUERY, scorer, case)
    assert first["hits"] == 0 and svc.index.calls == 3   # cold cache: 3 decodes
    for _ in range(4):
        r = svc.admin_search(QUERY, scorer, case)
        assert r["hits"] == 3                       # then everything from the cache
        assert r["results"] == first["results"]
    assert svc.index.calls == 3                     # never decoded again


@pytest.mark.parametrize("scorer", SCORERS)
def test_score_time_is_reported(svc, scorer):
    for case in ("C0", "C1", "C1"):
        r = svc.admin_search(QUERY, scorer, case)
        assert 0 <= r["score_ms"] <= r["time_ms"]
        assert r["score_ms"] + r["decode_ms"] <= r["time_ms"] + 0.02     # rounding
    rows = svc.stats_rows()
    assert all(0 <= row["mean_score_ms"] <= row["mean_ms"] for row in rows)


# ---------------------------------------------------------------- separation
def test_admin_caches_and_the_user_cache_are_distinct_objects(svc):
    caches = [ci.cache for ci in svc.caches.values()] + [svc.user_index.cache]
    assert len(svc.caches) == len(SCORERS) * len(CASES)
    assert len({id(c) for c in caches}) == len(caches)


@pytest.mark.parametrize("scorer", SCORERS)
@pytest.mark.parametrize("case", CACHED)
def test_filling_one_cache_leaves_the_others_empty(svc, scorer, case):
    svc.admin_search(QUERY, scorer, case)
    svc.admin_search(QUERY, scorer, case)
    sizes = all_cache_sizes(svc)
    assert sizes[scorer, case] == 3
    assert all(n == 0 for key, n in sizes.items() if key != (scorer, case))
    assert len(svc.user_index.cache) == 0


def test_a_warm_cache_does_not_help_the_other_cases(svc):
    s0 = SCORERS[0]
    svc.admin_search(QUERY, s0, "C1")
    assert svc.admin_search(QUERY, s0, "C1")["hits"] == 3          # C1 is warm
    for scorer in SCORERS:
        for case in CACHED:
            if (scorer, case) != (s0, "C1"):
                assert svc.admin_search(QUERY, scorer, case)["hits"] == 0  # still cold


def test_user_cache_is_separate_from_admin(svc):
    svc.user_search(QUERY)
    svc.user_search(QUERY)
    assert len(svc.user_index.cache) == 3
    assert svc.user_index.cache.stats.hits == 3
    assert all(n == 0 for n in all_cache_sizes(svc).values())          # admin untouched
    assert svc.stats_rows() == []                                       # no admin stats
    assert svc.admin_search(QUERY, SCORERS[0], "C3")["hits"] == 0      # admin C3 is cold


# ---------------------------------------------------------------- reset
def test_reset_empties_every_cache(svc):
    for scorer in SCORERS:
        for case in CASES:
            svc.admin_search(QUERY, scorer, case)
            svc.admin_search(QUERY, scorer, case)
    assert all(all_cache_sizes(svc)[s, c] == 3 for s in SCORERS for c in CACHED)

    svc.reset()

    for ci in svc.caches.values():
        assert len(ci.cache) == 0 and ci.cache.used == 0
        assert ci.cache.stats.hits == 0 and ci.cache.stats.misses == 0
    assert svc.stats_rows() == []
    for scorer in SCORERS:
        for case in CACHED:
            assert svc.admin_search(QUERY, scorer, case)["hits"] == 0      # really cold again


# ---------------------------------------------------------------- through HTTP
@pytest.fixture
def http(svc):
    server.service = svc
    httpd = HTTPServer(("127.0.0.1", 0), server.Handler)
    threading.Thread(target=httpd.serve_forever, daemon=True).start()
    base = f"http://127.0.0.1:{httpd.server_address[1]}"

    def call(path, body=None):
        data = None if body is None else json.dumps(body).encode()
        req = urllib.request.Request(base + path, data=data,
                                     headers={"Content-Type": "application/json"})
        with urllib.request.urlopen(req) as resp:
            return json.loads(resp.read())

    yield call
    httpd.shutdown()
    httpd.server_close()


def test_info_through_http(http, svc):
    info = http("/api/info")
    assert list(info["scorers"]) == SCORERS and info["default_scorer"] == SCORERS[0]
    assert "io_modes" not in info and "original_mb" not in info


def test_reset_button_through_http(http, svc):
    for case in CASES:
        http("/api/search", {"query": QUERY, "case": case})          # default scorer
    r = http("/api/search", {"query": QUERY, "scorer": SCORERS[0], "case": "C1"})
    assert r["hits"] == 3
    assert all(all_cache_sizes(svc)[SCORERS[0], c] == 3 for c in CACHED)
    http("/api/query", {"query": QUERY})                                 # user search
    assert len(http("/api/stats")) == 4

    assert http("/api/reset", {}) == {"ok": True}

    assert http("/api/stats") == []
    assert all(n == 0 for n in all_cache_sizes(svc).values())
    r = http("/api/search", {"query": QUERY, "scorer": SCORERS[0], "case": "C1"})
    assert r["hits"] == 0 and r["terms"] == 3
    assert len(svc.user_index.cache) == 3     # the user cache is not touched by the admin reset


@pytest.mark.parametrize("scorer", SCORERS)
def test_c0_through_http(http, svc, scorer):
    for _ in range(3):
        r = http("/api/search", {"query": QUERY, "scorer": scorer, "case": "C0"})
        assert r["hits"] == 0 and r["cache_mb"] == 0 and r["scorer"] == scorer
    assert svc.index.calls == 9


@pytest.mark.parametrize("body", [{"query": QUERY, "scorer": "gpu"},
                                  {"query": QUERY, "case": "C9"},
                                  {"query": QUERY, "index": "original", "scorer": "x"},
                                  {"query": ""}])
def test_bad_admin_requests_are_refused(http, body):
    with pytest.raises(urllib.error.HTTPError) as e:
        http("/api/search", body)
    assert e.value.code == 400


def test_read_mode_endpoint_is_gone(http):
    with pytest.raises(urllib.error.HTTPError) as e:
        http("/api/io", {"mode": "mmap"})
    assert e.value.code == 404


# ---------------------------------------------------------------- BM25 scorer
@pytest.mark.skipif(not NATIVE, reason="native library not built")
def test_openmp_and_numpy_scorers_give_the_same_pages(svc):
    """The admin switch between C++/OpenMP and NumPy does not change the results."""
    numpy_svc = SearchService(svc.index, svc.passages, capacity_mb=1, scorer="numpy")
    assert svc.scorer_name.startswith("C++ OpenMP") and numpy_svc.default_scorer == "numpy"
    for query in [QUERY, "river school", "zebra", "the of"]:
        for case in ("C0", "C3"):
            a = svc.admin_search(query, "openmp", case)
            b = svc.admin_search(query, "numpy", case)
            assert a["results"] == b["results"]
        for page in (1, 2):
            assert svc.user_search(query, page)["results"] == \
                numpy_svc.user_search(query, page)["results"]
