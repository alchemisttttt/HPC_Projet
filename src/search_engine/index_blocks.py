"""Out-of-core, parallel index construction (block-based, SPIMI style).

Phase 1 (parallel): the passages are cut into blocks of `block_size` passages.
    Each worker process reads its block straight from the on-disk dataset,
    analyzes it and writes a small partial index (compact numpy arrays) to disk.
Phase 2 (sequential merge): the block vocabularies are merged into one sorted
    lexicon, then every block's postings are scattered into the final
    `doc_ids.npy` / `tfs.npy` files, which are memory-mapped on disk.

Memory stays bounded: no process ever holds all the texts or all the postings
in Python objects. The result is identical to `build_index` (same term IDs,
same posting order), except that `tfs` is stored as uint16.
"""
import json
import os
import shutil
from array import array
from collections import Counter
from multiprocessing import Pool
from pathlib import Path

import numpy as np
from tqdm import tqdm

from search_engine.analyze import ANALYZER_ID, analyze
from search_engine.index_build import Index
from search_engine.index_io import save_index

READ_BATCH = 10_000          # passages read from disk at once inside a block

_texts = None                # per-worker handle on the dataset's "text" column


def _init_worker(dataset_dir):
    global _texts
    from datasets import load_from_disk
    _texts = load_from_disk(str(dataset_dir)).select_columns(["text"])


def _build_block(job):
    """Analyze passages [start, end) and save a partial index for them."""
    block_no, start, end, tmp_dir = job
    vocab = {}                                   # term -> local term ID
    term_ids, doc_ids, tfs = array("i"), array("i"), array("H")
    doc_len = np.zeros(end - start, dtype=np.int32)

    for batch_start in range(start, end, READ_BATCH):
        batch_end = min(batch_start + READ_BATCH, end)
        texts = _texts[batch_start:batch_end]["text"]
        for doc_id, text in enumerate(texts, start=batch_start):
            tokens = analyze(text)
            doc_len[doc_id - start] = len(tokens)
            for term, tf in Counter(tokens).items():
                tid = vocab.get(term)
                if tid is None:
                    tid = vocab[term] = len(vocab)
                term_ids.append(tid)
                doc_ids.append(doc_id)
                tfs.append(min(tf, 65535))

    # renumber local term IDs in alphabetical order, then group postings by term;
    # a stable sort keeps the doc IDs of each term in increasing order
    terms = sorted(vocab)
    rank = np.empty(len(terms), dtype=np.int32)
    rank[[vocab[t] for t in terms]] = np.arange(len(terms), dtype=np.int32)
    del vocab
    sorted_tid = rank[np.frombuffer(term_ids, dtype=np.int32)]
    order = np.argsort(sorted_tid, kind="stable")
    df = np.bincount(sorted_tid, minlength=len(terms)).astype(np.int64)

    path = Path(tmp_dir) / f"block_{block_no:05d}"
    np.savez(path, doc_ids=np.frombuffer(doc_ids, dtype=np.int32)[order],
             tfs=np.frombuffer(tfs, dtype=np.uint16)[order],
             df=df, doc_len=doc_len)
    with open(f"{path}.terms.json", "w", encoding="utf-8") as f:
        json.dump(terms, f, ensure_ascii=False)
    return block_no


def build_index_blocked(dataset_dir, out_dir, block_size=250_000, n_workers=None,
                        progress=True):
    """Build the index of an on-disk passages dataset and save it to `out_dir`."""
    from datasets import load_from_disk
    dataset_dir, out_dir = Path(dataset_dir), Path(out_dir)
    n_docs = len(load_from_disk(str(dataset_dir)))
    n_workers = n_workers or max(1, (os.cpu_count() or 2) - 1)

    tmp_dir = out_dir.parent / f"{out_dir.name}_blocks_tmp"
    shutil.rmtree(tmp_dir, ignore_errors=True)
    tmp_dir.mkdir(parents=True)
    out_dir.mkdir(parents=True, exist_ok=True)

    jobs = [(b, start, min(start + block_size, n_docs), str(tmp_dir))
            for b, start in enumerate(range(0, n_docs, block_size))]
    n_blocks = len(jobs)

    # ---- phase 1: partial indexes, in parallel ----
    if n_workers == 1:
        _init_worker(dataset_dir)
        results = map(_build_block, jobs)
        pool = None
    else:
        pool = Pool(n_workers, initializer=_init_worker, initargs=(str(dataset_dir),))
        results = pool.imap_unordered(_build_block, jobs)
    try:
        for _ in tqdm(results, total=n_blocks, desc=f"Blocks ({n_workers} workers)",
                      disable=not progress):
            pass
    finally:
        if pool is not None:
            pool.close()
            pool.join()

    def block_path(b):
        return tmp_dir / f"block_{b:05d}"

    # ---- phase 2a: global lexicon and document frequencies ----
    all_terms = set()
    for b in range(n_blocks):
        with open(f"{block_path(b)}.terms.json", encoding="utf-8") as f:
            all_terms.update(json.load(f))
    terms = sorted(all_terms)
    del all_terms
    lexicon = {term: t for t, term in enumerate(terms)}
    del terms

    df = np.zeros(len(lexicon), dtype=np.int64)
    for b in tqdm(range(n_blocks), desc="Lexicon", disable=not progress):
        with open(f"{block_path(b)}.terms.json", encoding="utf-8") as f:
            block_terms = json.load(f)
        gids = np.fromiter((lexicon[t] for t in block_terms), dtype=np.int64,
                           count=len(block_terms))
        np.save(f"{block_path(b)}.gids.npy", gids)
        with np.load(f"{block_path(b)}.npz") as blk:
            df[gids] += blk["df"]                 # gids are unique inside a block

    offsets = np.zeros(len(lexicon) + 1, dtype=np.int64)
    np.cumsum(df, out=offsets[1:])
    n_postings = int(offsets[-1])

    # ---- phase 2b: scatter every block into the final on-disk arrays ----
    # blocks are merged in passage order, so each posting list stays sorted
    doc_ids = np.lib.format.open_memmap(out_dir / "doc_ids.npy", mode="w+",
                                        dtype=np.int32, shape=(n_postings,))
    tfs = np.lib.format.open_memmap(out_dir / "tfs.npy", mode="w+",
                                    dtype=np.uint16, shape=(n_postings,))
    cursor = offsets[:-1].copy()                  # next free slot of each term
    doc_len_parts = []
    for b in tqdm(range(n_blocks), desc="Merging", disable=not progress):
        gids = np.load(f"{block_path(b)}.gids.npy")
        with np.load(f"{block_path(b)}.npz") as blk:
            bdf, b_ids, b_tfs = blk["df"], blk["doc_ids"], blk["tfs"]
            doc_len_parts.append(blk["doc_len"])
        block_starts = np.concatenate(([0], np.cumsum(bdf)[:-1]))
        dest = (np.repeat(cursor[gids] - block_starts, bdf)
                + np.arange(len(b_ids), dtype=np.int64))
        doc_ids[dest] = b_ids
        tfs[dest] = b_tfs
        cursor[gids] += bdf
    doc_ids.flush()
    tfs.flush()

    doc_len = np.concatenate(doc_len_parts) if doc_len_parts else np.zeros(0, np.int32)
    avg_len = float(doc_len.sum(dtype=np.int64)) / n_docs if n_docs else 0.0
    idf_values = np.log(1 + (n_docs - df + 0.5) / (df + 0.5))   # same formula as bm25.idf

    index = Index(lexicon, offsets, doc_ids, tfs, doc_len, idf_values, avg_len, ANALYZER_ID)
    save_index(index, out_dir, skip=("doc_ids", "tfs"))   # those two are already on disk
    shutil.rmtree(tmp_dir, ignore_errors=True)
    return index
