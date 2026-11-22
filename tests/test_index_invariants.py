import json

import numpy as np
import pytest
from pytest import approx

from helpers import DOCS, make_docs
from search_engine.engine import search
from search_engine.index_build import build_index
from search_engine.index_io import load_index, save_index


def test_tiny_index_by_hand():
    index = build_index(DOCS)
    assert list(index.lexicon) == ["batteri", "drone", "field", "fli", "low"]
    assert index.offsets.tolist() == [0, 2, 4, 5, 6, 8]
    assert index.doc_ids.tolist() == [1, 2, 0, 1, 0, 0, 1, 2]
    assert index.tfs.tolist() == [1, 2, 1, 1, 1, 1, 1, 1]
    assert index.doc_len.tolist() == [3, 3, 3]
    assert index.avg_len == 3.0
    assert index.idf[1] == approx(0.470004, abs=1e-5)    # drone
    assert index.idf[2] == approx(0.980829, abs=1e-5)    # field


def test_index_rules():
    index = build_index(make_docs())
    assert index.offsets[0] == 0
    assert np.all(np.diff(index.offsets) > 0)            # every term is in some document
    assert index.offsets[-1] == len(index.doc_ids) == len(index.tfs)
    assert len(index.lexicon) == len(index.offsets) - 1 == len(index.idf)
    for t in range(len(index.lexicon)):
        ids = index.doc_ids[index.offsets[t]:index.offsets[t + 1]]
        assert np.all(np.diff(ids) > 0)                  # sorted, no duplicates
    assert int(index.tfs.sum()) == int(index.doc_len.sum())


def test_save_and_load_roundtrip(tmp_path):
    index = build_index(DOCS)
    save_index(index, tmp_path)
    loaded = load_index(tmp_path)
    assert loaded.lexicon == index.lexicon
    assert np.array_equal(loaded.doc_ids, index.doc_ids)
    assert search("drone battery", loaded, k=3) == search("drone battery", index, k=3)


def test_wrong_analyzer_id_is_refused(tmp_path):
    save_index(build_index(DOCS), tmp_path)
    meta_path = tmp_path / "meta.json"
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    meta["analyzer_id"] = "something-else"
    meta_path.write_text(json.dumps(meta), encoding="utf-8")
    with pytest.raises(ValueError):
        load_index(tmp_path)