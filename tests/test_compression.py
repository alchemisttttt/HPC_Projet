import numpy as np
import pytest

from helpers import DOCS, make_docs
from search_engine.compression import (compress_index, delta_decode, delta_encode,
                                       load_compressed_index, varint_decode,
                                       varint_encode)
from search_engine.engine import search
from search_engine.index_build import build_index
from search_engine.index_io import save_index


def test_varint_known_bytes():
    data, n_bytes = varint_encode([0, 1, 127, 128, 300, 16384])
    assert n_bytes.tolist() == [1, 1, 1, 2, 2, 3]
    assert data.tolist() == [0x00, 0x01, 0x7F, 0x80, 0x01, 0xAC, 0x02, 0x80, 0x80, 0x01]


def test_varint_roundtrip_all_sizes():
    rng = np.random.default_rng(0)
    values = np.concatenate([[0, 2**7 - 1, 2**7, 2**14, 2**21, 2**28, 2**32 - 1],
                             rng.integers(0, 2**31, 10_000)])
    data, _ = varint_encode(values)
    assert np.array_equal(varint_decode(data), values)


def test_varint_empty():
    data, n_bytes = varint_encode([])
    assert len(data) == 0 and len(n_bytes) == 0
    assert len(varint_decode(data)) == 0


def test_delta_roundtrip_several_lists():
    ids = np.array([3, 7, 8, 120, 2, 5, 0, 10, 11])
    starts = np.array([0, 4, 6])                          # lists: [3,7,8,120] [2,5] [0,10,11]
    gaps = delta_encode(ids, starts)
    assert gaps.tolist() == [3, 4, 1, 112, 2, 3, 0, 10, 1]
    assert np.array_equal(delta_decode(gaps, starts), ids)


@pytest.mark.parametrize("chunk", [1, 7, 10_000])
def test_compressed_index_matches_original(tmp_path, chunk):
    index = build_index(make_docs(n=300))
    save_index(index, tmp_path / "orig")
    before = {p.name: p.read_bytes() for p in (tmp_path / "orig").iterdir()}

    compress_index(tmp_path / "orig", tmp_path / "comp", chunk_postings=chunk,
                   progress=False)
    comp = load_compressed_index(tmp_path / "comp")

    # original left untouched
    assert {p.name: p.read_bytes() for p in (tmp_path / "orig").iterdir()} == before
    for t in range(len(index.lexicon)):
        ids, tfs = comp.postings(t)
        exp_ids, exp_tfs = index.postings(t)
        assert np.array_equal(ids, exp_ids) and np.array_equal(tfs, exp_tfs)
    for q in ["drone battery", "apollo moon landing", "city river school"]:
        assert search(q, comp, k=10) == search(q, index, k=10)


def test_refuses_to_overwrite_original(tmp_path):
    save_index(build_index(DOCS), tmp_path)
    with pytest.raises(ValueError):
        compress_index(tmp_path, tmp_path, progress=False)
