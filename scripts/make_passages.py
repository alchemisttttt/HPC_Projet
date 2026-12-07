"""Build the passages from Wikipedia parquet files and save them to data/passages_en/.

The files are downloaded once (Hugging Face keeps them in its cache), then read from
disk, so a network problem cannot interrupt the build halfway.
"""
import time

import pyarrow.parquet as pq
from datasets import Dataset, concatenate_datasets
from huggingface_hub import hf_hub_download
from tqdm import tqdm

from search_engine.config import ROOT, load_config
from search_engine.passages import iter_passages

CHUNK = 20000          # passages per in-memory chunk (keeps Python objects small)


def read_articles(paths):
    """Yield articles {id, title, text} from the parquet files, in file order."""
    for path in paths:
        parquet = pq.ParquetFile(path)
        for batch in parquet.iter_batches(batch_size=1000, columns=["id", "title", "text"]):
            yield from batch.to_pylist()


def build_passages(articles, target, p_cfg, stats, chunk=CHUNK):
    chunks, rows = [], []
    passages = iter_passages(articles, target, p_cfg["target_words"],
                             p_cfg["min_paragraph_words"], p_cfg["max_words"], stats)
    for row in tqdm(passages, total=target, desc="Passages", unit="passage"):
        rows.append(row)
        if len(rows) == chunk:
            chunks.append(Dataset.from_list(rows))
            rows = []
    if rows:
        chunks.append(Dataset.from_list(rows))
    return concatenate_datasets(chunks) if chunks else None


def main(lang="en"):
    cfg = load_config()
    ds_cfg = cfg["datasets"][lang]
    out_dir = ROOT / ds_cfg["passages_dir"]
    if out_dir.exists():
        raise SystemExit(f"{out_dir} already exists. Rename or delete it first: the doc IDs "
                         f"change when the passages change, so old and new must never be mixed.")

    paths = [hf_hub_download(repo_id=ds_cfg["hf_name"], filename=name,
                             repo_type="dataset", revision=ds_cfg["hf_revision"])
             for name in ds_cfg["hf_files"]]

    stats = {}
    start = time.perf_counter()
    dataset = build_passages(read_articles(paths), ds_cfg["target_passages"],
                             cfg["passages"], stats)
    if dataset is None:
        raise SystemExit("No passages were produced. Check hf_files in config/datasets.yaml.")
    if stats["passages"] < ds_cfg["target_passages"]:
        print(f"WARNING: the files only gave {stats['passages']} passages (target "
              f"{ds_cfg['target_passages']}). Add the next file to hf_files in the config.")

    out_dir.parent.mkdir(parents=True, exist_ok=True)
    dataset.save_to_disk(str(out_dir))
    print(f"Done in {time.perf_counter() - start:.0f} s: {stats['articles']} articles -> "
          f"{stats['passages']} passages ({stats['passages'] / stats['articles']:.1f} per article)")
    print(f"Saved to {out_dir}. Write N = {len(dataset)} in docs/design.md.")


if __name__ == "__main__":
    main()