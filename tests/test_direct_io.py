import numpy as np
import pytest

from helpers import make_docs
from search_engine.compression import compress_index, load_compressed_index
from search_engine.direct_io import ALIGN, DirectArray, DirectFile
from search_engine.engine import search
from search_engine.index_build import build_index
from search_engine.index_io import load_index, save_index


@pytest.fixture
def blob(tmp_path):
    data = np.random.default_rng(0).integers(0, 256, 3 * ALIGN + 123, dtype=np.uint8)
    path = tmp_path / "blob.bin"
    data.tofile(path)
    return path, data


def test_direct_file_bypasses_cache_on_windows_and_linux(blob):
    import sys
    f = DirectFile(blob[0])
    assert f.bypass == (sys.platform == "win32" or sys.platform.startswith("linux"))
    f.close()


@pytest.mark.parametrize("offset,n", [
    (0, 1), (0, ALIGN), (1, 10), (ALIGN - 1, 2), (ALIGN, ALIGN),        # aligned / unaligned
    (100, 2 * ALIGN + 7), (3 * ALIGN, 123), (3 * ALIGN + 122, 1),       # up to the end of file
    (0, 3 * ALIGN + 123), (500, 0),                                     # whole file / empty
])
def test_direct_reads_match_normal_reads(blob, offset, n):
    path, data = blob
    f = DirectFile(path)
    assert np.array_equal(f.read(offset, n), data[offset:offset + n])
    f.close()


def test_read_outside_file_is_refused(blob):
    f = DirectFile(blob[0])
    with pytest.raises(ValueError):
        f.read(len(blob[1]) - 5, 10)
    f.close()


@pytest.mark.parametrize("dtype", [np.int32, np.uint16, np.int64])
def test_direct_array_npy_slices(tmp_path, dtype):
    arr = np.arange(5000, dtype=dtype) * 3
    np.save(tmp_path / "a.npy", arr)
    d = DirectArray(tmp_path / "a.npy")
    assert len(d) == len(arr) and d.dtype == arr.dtype and d.nbytes == arr.nbytes
    for a, b in [(0, 1), (7, 1999), (1024, 1024 + 2048), (4999, 5000), (0, 5000), (10, 10)]:
        got = d[a:b]
        assert got.dtype == arr.dtype and np.array_equal(got, arr[a:b])
    assert np.array_equal(d[np.int64(3):np.int64(9)], arr[3:9])     # numpy ints as bounds
    d.close()


def test_direct_index_gives_same_results(tmp_path):
    index = build_index(make_docs(n=300))
    save_index(index, tmp_path / "orig")
    compress_index(tmp_path / "orig", tmp_path / "comp", progress=False)
    direct = load_index(tmp_path / "orig", direct=True)
    comp_direct = load_compressed_index(tmp_path / "comp", direct=True, lexicon=direct.lexicon)
    assert isinstance(direct.doc_ids, DirectArray)
    assert isinstance(comp_direct.doc_bytes, DirectArray)
    for t in range(len(index.lexicon)):
        for got in (direct.postings(t), comp_direct.postings(t)):
            assert np.array_equal(got[0], index.postings(t)[0])
            assert np.array_equal(got[1], index.postings(t)[1])
    for q in ["drone battery", "city river school", "music album team season"]:
        assert search(q, direct, k=10) == search(q, index, k=10)
        assert search(q, comp_direct, k=10) == search(q, index, k=10)
