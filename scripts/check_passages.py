from datasets import load_from_disk

from search_engine.config import ROOT, load_config

cfg = load_config()
ds = load_from_disk(str(ROOT / cfg["datasets"]["en"]["passages_dir"]))

print("rows (this is N):", len(ds))
print("columns:", ds.column_names)

lengths = [len(t.split()) for t in ds["text"]]
print("words per passage: min", min(lengths),
      "| average", round(sum(lengths) / len(lengths), 1),
      "| max", max(lengths))
print("passages under 20 words:", sum(1 for n in lengths if n < 20))

for i in (0, len(ds) // 2, len(ds) - 1):
    print("-----", i, ds[i]["title"])
    print(ds[i]["text"][:300])