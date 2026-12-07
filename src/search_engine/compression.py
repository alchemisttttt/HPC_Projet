"""Posting-list compression: delta (gap) encoding followed by VarInt.

doc_ids of a posting list are sorted, e.g.  [3, 7, 8, 120, 121]
1) delta encoding keeps the first ID and then the gaps:  [3, 4, 1, 112, 1]
   -> small numbers instead of large ones.
2) VarInt (LEB128) writes each number on as few bytes as needed:
   7 useful bits per byte, the high bit (0x80) means "another byte follows".
       value < 2^7  -> 1 byte      value < 2^14 -> 2 bytes
       value < 2^21 -> 3 bytes     value < 2^28 -> 4 bytes    else 5 bytes
tfs are not sorted, so they only get VarInt (most are 1 byte).

Every function is vectorized with numpy, no Python loop over postings.
"""
import json
import shutil
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from tqdm import tqdm

from search_engine.analyze import ANALYZER_ID

FORMAT = "delta+varint-v1"
CHUNK_POSTINGS = 20_000_000      # postings encoded at once (bounds RAM use)
MAX_VARINT_BYTES = 5             # enough for any 32-bit value


# ---------------------------------------------------------------- VarInt

def varint_encode(values):
    """Encode non-negative integers (< 2^35). Returns (bytes as uint8, n_bytes per value)."""
    values = np.asarray(values, dtype=np.uint64)
    n_bytes = np.ones(len(values), dtype=np.int64)
    for k in range(1, MAX_VARINT_BYTES):
        n_bytes += values >= (1 << (7 * k))
    starts = np.zeros(len(values), dtype=np.int64)
    np.cumsum(n_bytes[:-1], out=starts[1:])
    out = np.empty(int(n_bytes.sum()), dtype=np.uint8)
    for k in range(MAX_VARINT_BYTES):
        m = n_bytes > k                                  # values that have a k-th byte
        if not m.any():
            break
        byte = (values[m] >> np.uint64(7 * k)) & np.uint64(0x7F)
        more = n_bytes[m] > k + 1                        # continuation bit
        out[starts[m] + k] = byte.astype(np.uint8) | (more.astype(np.uint8) << 7)
    return out, n_bytes


def varint_decode(data):
    """Decode a byte buffer produced by varint_encode. Returns int64 values."""
    data = np.asarray(data, dtype=np.uint8)
    ends = np.flatnonzero(data < 0x80)                   # last byte of each value
    starts = np.empty_like(ends)
    starts[:1] = 0
    starts[1:] = ends[:-1] + 1
    lengths = ends - starts + 1
    values = np.zeros(len(ends), dtype=np.int64)
    for k in range(int(lengths.max()) if len(lengths) else 0):
        m = lengths > k
        values[m] |= (data[starts[m] + k] & 0x7F).astype(np.int64) << (7 * k)
    return values


# ---------------------------------------------------------------- delta

def delta_encode(doc_ids, list_starts):
    """Gaps inside each posting list; the first ID of each list is kept as is.
    `list_starts` = position of the first posting of every list in `doc_ids`."""
    ids = np.asarray(doc_ids, dtype=np.int64)
    gaps = np.empty_like(ids)
    gaps[:1] = ids[:1]
    gaps[1:] = ids[1:] - ids[:-1]
    gaps[list_starts] = ids[list_starts]
    return gaps


def delta_decode(gaps, list_starts):
    """Inverse of delta_encode (prefix sums restarted at every list start)."""
    gaps = np.asarray(gaps, dtype=np.int64)
    total = np.cumsum(gaps)
    if len(list_starts) == 0:
        return total
    list_starts = np.asarray(list_starts, dtype=np.int64)
    before = total[list_starts] - gaps[list_starts]      # running sum before each list
    lengths = np.diff(np.append(list_starts, len(gaps)))
    return total - np.repeat(before, lengths)


# ---------------------------------------------------------------- index

@dataclass
class CompressedIndex:
    lexicon: dict
    doc_bytes: np.ndarray       # delta+VarInt doc_ids of every list, glued together
    doc_offsets: np.ndarray     # list of term t = doc_bytes[doc_offsets[t]:doc_offsets[t+1]]
    tf_bytes: np.ndarray        # VarInt tfs
    tf_offsets: np.ndarray
    doc_len: np.ndarray
    idf: np.ndarray
    avg_len: float
    analyzer_id: str

    @property
    def n_docs(self):
        return len(self.doc_len)

    def postings(self, t):
        """Decode the posting list of term ID t -> (doc_ids, tfs)."""
        gaps = varint_decode(self.doc_bytes[self.doc_offsets[t]:self.doc_offsets[t + 1]])
        tfs = varint_decode(self.tf_bytes[self.tf_offsets[t]:self.tf_offsets[t + 1]])
        return np.cumsum(gaps), tfs


def _chunks(offsets, chunk_postings):
    """Split the term IDs into ranges [t0, t1) holding about chunk_postings postings."""
    n_terms = len(offsets) - 1
    t0 = 0
    while t0 < n_terms:
        t1 = int(np.searchsorted(offsets, offsets[t0] + chunk_postings, side="right")) - 1
        t1 = min(max(t1, t0 + 1), n_terms)               # at least one term per chunk
        yield t0, t1
        t0 = t1


def compress_index(src_dir, dst_dir, chunk_postings=CHUNK_POSTINGS, progress=True):
    """Read the uncompressed index in src_dir (left untouched) and write a
    delta+VarInt compressed copy to dst_dir."""
    src_dir, dst_dir = Path(src_dir), Path(dst_dir)
    if src_dir.resolve() == dst_dir.resolve():
        raise ValueError("dst_dir must differ from src_dir: the original index is kept")
    dst_dir.mkdir(parents=True, exist_ok=True)

    offsets = np.load(src_dir / "offsets.npy")
    doc_ids = np.load(src_dir / "doc_ids.npy", mmap_mode="r")   # read-only
    tfs = np.load(src_dir / "tfs.npy", mmap_mode="r")
    n_terms = len(offsets) - 1

    doc_offsets = np.zeros(n_terms + 1, dtype=np.int64)
    tf_offsets = np.zeros(n_terms + 1, dtype=np.int64)
    doc_pos = tf_pos = 0
    with open(dst_dir / "doc_bytes.bin", "wb") as f_doc, \
         open(dst_dir / "tf_bytes.bin", "wb") as f_tf:
        chunks = list(_chunks(offsets, chunk_postings))
        for t0, t1 in tqdm(chunks, desc="Compressing", disable=not progress):
            p0, p1 = int(offsets[t0]), int(offsets[t1])
            starts = offsets[t0:t1] - p0                 # list starts inside the chunk

            enc, nb = varint_encode(delta_encode(doc_ids[p0:p1], starts))
            byte_start = np.concatenate(([0], np.cumsum(nb)))
            doc_offsets[t0:t1] = doc_pos + byte_start[starts]
            enc.tofile(f_doc)
            doc_pos += len(enc)

            enc, nb = varint_encode(tfs[p0:p1])
            byte_start = np.concatenate(([0], np.cumsum(nb)))
            tf_offsets[t0:t1] = tf_pos + byte_start[starts]
            enc.tofile(f_tf)
            tf_pos += len(enc)
    doc_offsets[n_terms] = doc_pos
    tf_offsets[n_terms] = tf_pos

    np.save(dst_dir / "doc_offsets.npy", doc_offsets)
    np.save(dst_dir / "tf_offsets.npy", tf_offsets)
    for name in ("lexicon.json", "doc_len.npy", "idf.npy"):  # unchanged parts: copied
        shutil.copyfile(src_dir / name, dst_dir / name)
    with open(src_dir / "meta.json", encoding="utf-8") as f:
        meta = json.load(f)
    meta.update(format=FORMAT, doc_bytes=doc_pos, tf_bytes=tf_pos)
    with open(dst_dir / "meta.json", "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2)
    return meta


def load_compressed_index(directory, mmap=False, direct=False, lexicon=None):
    """mmap=True  : compressed bytes read through the OS file cache (memory map).
    direct=True: compressed bytes read from disk with direct I/O (no OS cache).
    neither    : everything loaded in RAM.
    lexicon    : an already loaded lexicon to share (saves RAM)."""
    directory = Path(directory)
    with open(directory / "meta.json", encoding="utf-8") as f:
        meta = json.load(f)
    if meta.get("format") != FORMAT:
        raise ValueError(f"{directory} is not a {FORMAT} index")
    if meta["analyzer_id"] != ANALYZER_ID:
        raise ValueError(f"Index built with analyzer {meta['analyzer_id']!r}, "
                         f"but the code uses {ANALYZER_ID!r}. Rebuild the index.")
    if lexicon is None:
        with open(directory / "lexicon.json", encoding="utf-8") as f:
            lexicon = json.load(f)
    mode = "r" if mmap and not direct else None
    if direct:
        from search_engine.direct_io import DirectArray
        doc_bytes = DirectArray(directory / "doc_bytes.bin", np.uint8)
        tf_bytes = DirectArray(directory / "tf_bytes.bin", np.uint8)
    elif mmap:
        doc_bytes = np.memmap(directory / "doc_bytes.bin", dtype=np.uint8, mode="r")
        tf_bytes = np.memmap(directory / "tf_bytes.bin", dtype=np.uint8, mode="r")
    else:
        doc_bytes = np.fromfile(directory / "doc_bytes.bin", dtype=np.uint8)
        tf_bytes = np.fromfile(directory / "tf_bytes.bin", dtype=np.uint8)
    return CompressedIndex(
        lexicon=lexicon,
        doc_bytes=doc_bytes, doc_offsets=np.load(directory / "doc_offsets.npy"),
        tf_bytes=tf_bytes, tf_offsets=np.load(directory / "tf_offsets.npy"),
        doc_len=np.load(directory / "doc_len.npy", mmap_mode=mode),
        idf=np.load(directory / "idf.npy", mmap_mode=mode),
        avg_len=meta["avg_len"], analyzer_id=meta["analyzer_id"])
