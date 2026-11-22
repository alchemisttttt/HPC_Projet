from pytest import approx

from helpers import DOCS, make_docs
from search_engine import brute_force
from search_engine.engine import search
from search_engine.index_build import build_index

QUERIES = ["drone battery", "apollo moon landing", "school music",
           "river", "war state city team", "drone drone"]


def test_v1_hand_calculated_ranking():
    result = search("drone battery", build_index(DOCS), k=3)
    assert [doc_id for doc_id, _ in result] == [1, 2, 0]
    assert [s for _, s in result] == approx([0.940007, 0.646255, 0.470004], abs=1e-5)


def test_unknown_and_empty_queries():
    index = build_index(DOCS)
    assert search("zebra", index) == []
    assert search("", index) == []
    assert search("the of", index) == []


def test_v1_matches_v0():
    docs = make_docs()
    index = build_index(docs)
    for query in QUERIES:
        v0 = brute_force.search(query, docs, k=10)
        v1 = search(query, index, k=10)
        assert [d for d, _ in v1] == [d for d, _ in v0], query
        assert [s for _, s in v1] == approx([s for _, s in v0]), query