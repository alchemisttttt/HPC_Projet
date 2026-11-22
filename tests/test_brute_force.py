from pytest import approx

from search_engine.brute_force import search

DOCS = [
    "drone flies field",        # drone, fli, field
    "drone battery low",        # drone, batteri, low
    "battery low battery",      # batteri, low, batteri
]


def test_hand_calculated_ranking():
    result = search("drone battery", DOCS, k=3)
    assert [doc_id for doc_id, _ in result] == [1, 2, 0]
    assert result[0][1] == approx(0.940007, abs=1e-5)
    assert result[1][1] == approx(0.646255, abs=1e-5)
    assert result[2][1] == approx(0.470004, abs=1e-5)


def test_unknown_word_returns_nothing():
    assert search("zebra", DOCS) == []


def test_empty_query_returns_nothing():
    assert search("", DOCS) == []
    assert search("the of", DOCS) == []        # only stopwords


def test_repeated_query_word_counts_once():
    assert search("drone drone", DOCS) == search("drone", DOCS)


def test_k_limits_results():
    assert len(search("drone battery", DOCS, k=2)) == 2


def test_fewer_matches_than_k():
    assert len(search("field", DOCS, k=10)) == 1