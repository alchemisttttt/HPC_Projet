import numpy as np
import pytest

from helpers import make_docs
from search_engine.cache import (CountMinSketch, LRUCache, NoCache, SLRUCache,
                                 WTinyLFUCache, make_cache)
from search_engine.cached_index import CachedIndex
from search_engine.compression import compress_index, load_compressed_index
from search_engine.engine import search
from search_engine.index_build import build_index
from search_engine.index_io import load_index, save_index


def keys(cache):
    return {k for k in range(100) if cache.get(k) is not None}


def test_no_cache_never_hits():
    c = NoCache()
    c.put(1, "x", 1)
    assert c.get(1) is None and c.stats.hit_rate == 0


def test_lru_evicts_least_recently_used():
    c = LRUCache(3)
    for k in (1, 2, 3):
        c.put(k, k, 1)
    c.get(1)                       # 1 becomes most recent -> 2 is the LRU
    c.put(4, 4, 1)
    assert c.get(2) is None and c.get(1) == 1 and c.get(4) == 4


def test_lru_respects_byte_budget():
    c = LRUCache(10)
    c.put(1, "a", 6)
    c.put(2, "b", 6)               # 1 must go
    c.put(3, "c", 50)              # larger than the cache: ignored
    assert c.get(1) is None and c.get(2) == "b" and c.get(3) is None
    assert c.used <= 10


def test_slru_is_scan_resistant():
    c = SLRUCache(10, protected_ratio=0.8)
    for k in (1, 2):
        c.put(k, k, 1)
        c.get(k)                   # second access -> protected
    for k in range(10, 40):        # long scan of one-off keys
        c.get(k)
        c.put(k, k, 1)
    assert c.get(1) == 1 and c.get(2) == 2

    lru = LRUCache(10)             # same scenario: plain LRU loses them
    for k in (1, 2):
        lru.put(k, k, 1)
        lru.get(k)
    for k in range(10, 40):
        lru.get(k)
        lru.put(k, k, 1)
    assert lru.get(1) is None and lru.get(2) is None


def test_count_min_sketch_counts_and_ages():
    s = CountMinSketch(width=64, sample_size=1000)
    for _ in range(5):
        s.increment("a")
    assert s.estimate("a") >= 5 and s.estimate("never") <= 5
    for _ in range(30):
        s.increment("b")
    assert s.estimate("b") == 15   # 4-bit counters saturate at 15


def test_wtinylfu_keeps_frequent_items_against_one_hit_wonders():
    c = WTinyLFUCache(100, window_ratio=0.02)
    for _ in range(5):             # 1..9 are popular
        for k in range(1, 10):
            if c.get(k) is None:
                c.put(k, k, 10)
    for k in range(100, 300):      # flood of one-off keys
        if c.get(k) is None:
            c.put(k, k, 10)
    kept = sum(c.get(k) is not None for k in range(1, 10))
    assert kept >= 7
    assert c.stats.rejections > 0
    assert c.used <= 100


@pytest.mark.parametrize("kind", ["original", "compressed"])
@pytest.mark.parametrize("policy", ["C0", "C1", "C2", "C3"])
def test_cached_search_identical(tmp_path, policy, kind):
    index = build_index(make_docs(n=300))
    save_index(index, tmp_path / "orig")
    compress_index(tmp_path / "orig", tmp_path / "comp", progress=False)
    base = (load_index(tmp_path / "orig", mmap=True) if kind == "original"
            else load_compressed_index(tmp_path / "comp"))
    cidx = CachedIndex(base, make_cache(policy, 20_000))
    queries = ["drone battery", "city river", "drone battery", "music album team"] * 5
    for q in queries:
        assert search(q, cidx, k=10) == search(q, index, k=10)
    if policy != "C0":
        assert cidx.cache.stats.hits > 0
    assert cidx.cache.used <= 20_000
