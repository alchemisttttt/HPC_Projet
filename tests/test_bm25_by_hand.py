from pytest import approx

from search_engine.bm25 import idf, term_score

N, AVG_LEN = 3, 3.0    # tiny corpus: 3 documents of 3 terms each


def test_idf_values():
    assert idf(N, 2) == approx(0.470004, abs=1e-5)
    assert idf(N, 1) == approx(0.980829, abs=1e-5)


def test_term_frequency_one():
    # document length equals the average, so the length factor is 1
    assert term_score(1, 3, AVG_LEN, idf(N, 2)) == approx(0.470004, abs=1e-5)


def test_term_frequency_saturates():
    one = term_score(1, 3, AVG_LEN, idf(N, 2))
    two = term_score(2, 3, AVG_LEN, idf(N, 2))
    assert two == approx(0.646255, abs=1e-5)
    assert two < 2 * one          # the second occurrence adds less than the first


def test_longer_document_scores_lower():
    short = term_score(1, 3, AVG_LEN, idf(N, 2))
    long = term_score(1, 6, AVG_LEN, idf(N, 2))
    assert long < short