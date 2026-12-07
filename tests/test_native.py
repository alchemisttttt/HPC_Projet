import numpy as np
import pytest
from pytest import approx

from helpers import DOCS, make_docs
from search_engine.engine import search
from search_engine.index_build import build_index

parallel_cpu = pytest.importorskip("search_engine.parallel_cpu")
if not parallel_cpu.library_available():
    pytest.skip("native library not built (run native/build.bat or native/build.sh)",
                allow_module_level=True)

QUERIES = ["drone battery", "apollo moon landing", "school music", "river",
           "war state city team", "drone drone", "zebra", "", "the of",
           "moon zebra", "season album engine low field"]


def same_results(got, expected):
    assert [d for d, _ in got] == [d for d, _ in expected]
    assert [s for _, s in got] == approx([s for _, s in expected], rel=1e-9, abs=1e-12)


def test_library_was_built_with_openmp():
    assert parallel_cpu.has_openmp(), "rebuild with /openmp (MSVC) or -fopenmp (g++)"


def test_tiny_corpus_hand_calculated_ranking():
    index = build_index(DOCS)
    result = parallel_cpu.search_batch(["drone battery"], index, k=3)[0]
    assert [d for d, _ in result] == [1, 2, 0]
    assert [s for _, s in result] == approx([0.940007, 0.646255, 0.470004], abs=1e-5)


@pytest.mark.parametrize("n_threads", [1, 2, 4, 8])
def test_matches_v1_for_every_thread_count(n_threads):
    docs = make_docs()
    index = build_index(docs)
    batch = parallel_cpu.search_batch(QUERIES, index, k=10, n_threads=n_threads)
    for query, got in zip(QUERIES, batch):
        same_results(got, search(query, index, k=10))


def test_threads_give_identical_results():
    index = build_index(make_docs())
    one = parallel_cpu.search_batch(QUERIES * 20, index, k=10, n_threads=1)
    many = parallel_cpu.search_batch(QUERIES * 20, index, k=10, n_threads=8)
    assert one == many


def test_empty_unknown_and_stopword_queries_return_nothing():
    index = build_index(DOCS)
    for q in ["", "zebra", "the of"]:
        assert parallel_cpu.search_batch([q], index, k=5) == [[]]


def test_fewer_matches_than_k_is_not_padded_in_results():
    index = build_index(DOCS)
    result = parallel_cpu.search_batch(["field"], index, k=10)[0]
    assert len(result) == 1


def test_k_larger_and_smaller_than_matches():
    index = build_index(make_docs())
    for k in (1, 3, 50):
        got = parallel_cpu.search_batch(["moon", "war state"], index, k=k)
        for query, g in zip(["moon", "war state"], got):
            same_results(g, search(query, index, k=k))


def test_ties_are_broken_by_lower_doc_id():
    docs = ["apollo moon"] * 6 + ["moon"] + ["apollo moon"] * 3
    index = build_index(docs)
    got = parallel_cpu.search_batch(["apollo moon"], index, k=4)[0]
    assert [d for d, _ in got] == [0, 1, 2, 3]
    same_results(got, search("apollo moon", index, k=4))


def test_batch_with_empty_query_in_the_middle():
    index = build_index(make_docs())
    queries = ["moon", "", "war state"]
    got = parallel_cpu.search_batch(queries, index, k=5, n_threads=4)
    assert got[1] == []
    same_results(got[0], search("moon", index, k=5))
    same_results(got[2], search("war state", index, k=5))


def test_wrong_dtype_is_refused():
    index = build_index(DOCS)
    index.doc_ids = index.doc_ids.astype(np.int64)      # wrong type on purpose
    q_terms, q_offsets = parallel_cpu.prepare_queries(["drone"], index)
    with pytest.raises(Exception):
        parallel_cpu.score_prepared(q_terms, q_offsets, index)