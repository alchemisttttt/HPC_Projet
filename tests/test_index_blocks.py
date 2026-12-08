import numpy as np
import pytest
from datasets import Dataset

from helpers import make_docs
from search_engine.engine import search
from search_engine.index_blocks import build_index_blocked
from search_engine.index_build import build_index
from search_engine.index_io import load_index


@pytest.mark.parametrize("n_workers", [1, 2])
def test_blocked_index_equals_simple_index(tmp_path, n_workers):
    docs = make_docs(n=300) + [""]                       # include an empty passage
    Dataset.from_dict({"text": docs}).save_to_disk(str(tmp_path / "passages"))

    expected = build_index(docs)
    build_index_blocked(tmp_path / "passages", tmp_path / "index",
                        block_size=47, n_workers=n_workers, progress=False)
    got = load_index(tmp_path / "index")

    assert got.lexicon == expected.lexicon
    assert np.array_equal(got.offsets, expected.offsets)
    assert np.array_equal(got.doc_ids, expected.doc_ids)
    assert np.array_equal(got.tfs, expected.tfs)
    assert np.array_equal(got.doc_len, expected.doc_len)
    assert np.allclose(got.idf, expected.idf)
    assert got.avg_len == pytest.approx(expected.avg_len)
    assert search("drone battery", got, k=5) == search("drone battery", expected, k=5)
