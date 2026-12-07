import numpy as np
import pytest

from helpers import make_docs
from search_engine.engine import search
from search_engine.index_build import build_index
from search_engine.index_prefix import prefix_index

DOCS = make_docs(300)
FULL = build_index(DOCS)


@pytest.mark.parametrize("n", [1, 5, 50, 299])
def test_prefix_equals_a_fresh_build(n):
    fresh = build_index(DOCS[:n])
    derived = prefix_index(FULL, n)
    assert list(derived.lexicon.items()) == list(fresh.lexicon.items())   # same IDs, same order
    for name in ("offsets", "doc_ids", "tfs", "doc_len", "idf"):
        assert np.array_equal(getattr(derived, name), getattr(fresh, name)), name
    assert derived.avg_len == fresh.avg_len


def test_prefix_gives_the_same_search_results():
    fresh = build_index(DOCS[:80])
    derived = prefix_index(FULL, 80)
    for query in ["drone battery", "moon landing", "war state city", "river"]:
        assert search(query, derived, k=10) == search(query, fresh, k=10)


def test_prefix_of_the_whole_index_is_the_index():
    assert prefix_index(FULL, len(DOCS)) is FULL
    assert prefix_index(FULL, len(DOCS) + 100) is FULL