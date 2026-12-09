"""Checks of the web UI caches:
  - C0 (no cache) never stores anything and decodes every list every time
  - the admin reset empties every cache
  - every (index, case) cache is separate, and the user cache is separate too
"""
import json
import sys
import threading
import urllib.request
from http.server import HTTPServer
from pathlib import Path

import pytest

from helpers import make_docs
from search_engine.compression import compress_index, load_compressed_index
from search_engine.index_build import build_index
from search_engine.index_io import load_index, save_index

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "app"))
import server  # noqa: E402
from service import CASES, SearchService  # noqa: E402

KINDS = ["original", "compressed"]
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
    index = build_index(docs)
    save_index(index, tmp_path / "orig")
    compress_index(tmp_path / "orig", tmp_path / "comp", progress=False)
    passages = [{"title": f"Doc {i}", "text": d} for i, d in enumerate(docs)]
    io_modes = {
        "direct": (Counting(load_index(tmp_path / "orig", direct=True)),
                   Counting(load_compressed_index(tmp_path / "comp", direct=True))),
        "mmap": (Counting(load_index(tmp_path / "orig", mmap=True)),
                 Counting(load_compressed_index(tmp_path / "comp", mmap=True))),
    }
    return SearchService(io_modes, passages, capacity_mb=1)


def all_cache_sizes(svc):
    return {key: len(ci.cache) for key, ci in svc.caches.items()}


# ---------------------------------------------------------------- C0
@pytest.mark.parametrize("kind", KINDS)
def test_c0_never_uses_the_cache(svc, kind):
    base = svc.indexes[kind]
    for i in range(1, 6):
        r = svc.admin_search(QUERY, kind, "C0")
        assert r["terms"] == 3
        assert r["hits"] == 0                       # nothing ever comes from a cache
        assert r["cache_mb"] == 0
        assert base.calls == 3 * i                  # the 3 lists are decoded EVERY time
    cache = svc.caches[kind, "C0"].cache
    assert len(cache) == 0 and cache.used == 0 and cache.stats.hits == 0
    assert svc.stats_rows()[0]["hit_rate"] is None  # shown as "–" in the admin table


@pytest.mark.parametrize("kind", KINDS)
@pytest.mark.parametrize("case", CACHED)
def test_cached_cases_decode_only_once(svc, kind, case):
    base = svc.indexes[kind]
    first = svc.admin_search(QUERY, kind, case)
    assert first["hits"] == 0 and base.calls == 3   # cold cache: 3 decodes
    for _ in range(4):
        r = svc.admin_search(QUERY, kind, case)
        assert r["hits"] == 3                       # then everything from the cache
        assert r["results"] == first["results"]
    assert base.calls == 3                          # never decoded again


# ---------------------------------------------------------------- separation
def test_the_8_admin_caches_and_the_user_cache_are_distinct_objects(svc):
    caches = [ci.cache for ci in svc.caches.values()] + [svc.user_index.cache]
    assert len(svc.caches) == 8
    assert len({id(c) for c in caches}) == 9


@pytest.mark.parametrize("kind", KINDS)
@pytest.mark.parametrize("case", CACHED)
def test_filling_one_cache_leaves_the_others_empty(svc, kind, case):
    svc.admin_search(QUERY, kind, case)
    svc.admin_search(QUERY, kind, case)
    sizes = all_cache_sizes(svc)
    assert sizes[kind, case] == 3
    assert all(n == 0 for key, n in sizes.items() if key != (kind, case))
    assert len(svc.user_index.cache) == 0


def test_a_warm_cache_does_not_help_the_other_cases(svc):
    svc.admin_search(QUERY, "compressed", "C1")
    assert svc.admin_search(QUERY, "compressed", "C1")["hits"] == 3     # C1 is warm
    for kind in KINDS:
        for case in CACHED:
            if (kind, case) != ("compressed", "C1"):
                assert svc.admin_search(QUERY, kind, case)["hits"] == 0  # still cold


def test_user_cache_is_separate_from_admin(svc):
    svc.user_search(QUERY)
    svc.user_search(QUERY)
    assert len(svc.user_index.cache) == 3
    assert svc.user_index.cache.stats.hits == 3
    assert all(n == 0 for n in all_cache_sizes(svc).values())          # admin untouched
    assert svc.stats_rows() == []                                       # no admin stats
    assert svc.admin_search(QUERY, "compressed", "C3")["hits"] == 0     # admin C3 is cold


# ---------------------------------------------------------------- reset
def test_reset_empties_every_cache(svc):
    for kind in KINDS:
        for case in CASES:
            svc.admin_search(QUERY, kind, case)
            svc.admin_search(QUERY, kind, case)
    assert all(all_cache_sizes(svc)[k, c] == 3 for k in KINDS for c in CACHED)

    svc.reset()

    for ci in svc.caches.values():
        assert len(ci.cache) == 0 and ci.cache.used == 0
        assert ci.cache.stats.hits == 0 and ci.cache.stats.misses == 0
    assert svc.stats_rows() == []
    for kind in KINDS:
        for case in CACHED:
            assert svc.admin_search(QUERY, kind, case)["hits"] == 0      # really cold again


# ---------------------------------------------------------------- read modes
def test_switching_read_mode_uses_other_indexes_and_resets(svc):
    assert svc.io_mode == "direct"
    svc.admin_search(QUERY, "compressed", "C1")
    svc.admin_search(QUERY, "compressed", "C1")
    assert svc.io_modes["direct"][1].calls == 3

    svc.set_io("mmap")
    assert all(n == 0 for n in all_cache_sizes(svc).values())      # caches emptied
    assert svc.stats_rows() == []                                   # stats emptied
    r = svc.admin_search(QUERY, "compressed", "C1")
    assert r["io"] == "mmap" and r["hits"] == 0
    assert svc.io_modes["mmap"][1].calls == 3                       # mmap index used
    assert svc.io_modes["direct"][1].calls == 3                     # direct one untouched


def test_both_read_modes_give_the_same_results(svc):
    for kind in KINDS:
        direct = svc.admin_search(QUERY, kind, "C0")["results"]
        svc.set_io("mmap")
        assert svc.admin_search(QUERY, kind, "C0")["results"] == direct
        svc.set_io("direct")


def test_user_engine_keeps_direct_mode_when_admin_switches(svc):
    svc.set_io("mmap")
    svc.user_search(QUERY)
    assert svc.io_modes["direct"][1].calls == 3                     # user: direct + compressed
    assert svc.io_modes["mmap"][1].calls == 0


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


def test_reset_button_through_http(http, svc):
    for case in CASES:
        http("/api/search", {"query": QUERY, "index": "compressed", "case": case})
    r = http("/api/search", {"query": QUERY, "index": "compressed", "case": "C1"})
    assert r["hits"] == 3
    assert all(all_cache_sizes(svc)["compressed", c] == 3 for c in CACHED)
    http("/api/query", {"query": QUERY})                                 # user search
    assert len(http("/api/stats")) == 4

    assert http("/api/reset", {}) == {"ok": True}

    assert http("/api/stats") == []
    assert all(n == 0 for n in all_cache_sizes(svc).values())
    r = http("/api/search", {"query": QUERY, "index": "compressed", "case": "C1"})
    assert r["hits"] == 0 and r["terms"] == 3
    assert len(svc.user_index.cache) == 3     # the user cache is not touched by the admin reset


def test_c0_through_http(http, svc):
    for _ in range(3):
        r = http("/api/search", {"query": QUERY, "index": "original", "case": "C0"})
        assert r["hits"] == 0 and r["cache_mb"] == 0
    assert svc.indexes["original"].calls == 9


# ---------------------------------------------------------------- BM25 scorer
@pytest.mark.skipif(not __import__("service").native_scorer_available(),
                    reason="native library not built")
def test_native_and_numpy_scorers_give_the_same_pages(svc):
    """The server scores with C++/OpenMP when the library is built: same results as NumPy."""
    numpy_svc = SearchService(svc.io_modes, svc.passages, capacity_mb=1, scorer="numpy")
    assert svc.scorer_name.startswith("native") and numpy_svc.scorer_name == "numpy"
    for query in [QUERY, "river school", "zebra", "the of"]:
        for kind in KINDS:
            a = svc.admin_search(query, kind, "C3")
            b = numpy_svc.admin_search(query, kind, "C3")
            assert a["results"] == b["results"]
        for page in (1, 2):
            assert svc.user_search(query, page)["results"] == \
                numpy_svc.user_search(query, page)["results"]
