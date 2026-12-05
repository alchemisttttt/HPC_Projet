from datasets import Dataset, Features, Value, load_dataset

from search_engine.config import ROOT, load_config
from search_engine.passages import split_article

FEATURES = Features({
    "article_id": Value("string"),
    "title": Value("string"),
    "text": Value("string"),
})

PRINT_EVERY = 50_000  # articles between progress messages


def generate_passages(hf_name, hf_config, n_articles,
                      target_words, min_paragraph_words, max_words):
    """Stream articles and yield passages one by one (nothing kept in RAM)."""
    ds = load_dataset(hf_name, hf_config, split="train", streaming=True)

    n_done = 0
    n_passages = 0
    for article in ds.take(n_articles):
        n_done += 1
        passages = split_article(
            article["text"],
            target_words=target_words,
            min_paragraph_words=min_paragraph_words,
            max_words=max_words,
        )
        for text in passages:
            n_passages += 1
            yield {
                "article_id": article["id"],
                "title": article["title"],
                "text": text,
            }
        if n_done % PRINT_EVERY == 0:
            print(f"{n_done} articles -> {n_passages} passages", flush=True)

    print(f"Done: {n_done} articles -> {n_passages} passages "
          f"({n_passages / max(n_done, 1):.1f} per article)", flush=True)


def main(lang="en"):
    cfg = load_config()
    ds_cfg = cfg["datasets"][lang]
    p_cfg = cfg["passages"]
    out_dir = ROOT / ds_cfg["passages_dir"]

    # from_generator writes to an on-disk Arrow file in batches,
    # so memory stays flat no matter how many articles we process.
    passages = Dataset.from_generator(
        generate_passages,
        features=FEATURES,
        gen_kwargs={
            "hf_name": ds_cfg["hf_name"],
            "hf_config": ds_cfg["hf_config"],
            "n_articles": ds_cfg["n_articles"],
            "target_words": p_cfg["target_words"],
            "min_paragraph_words": p_cfg["min_paragraph_words"],
            "max_words": p_cfg["max_words"],
        },
    )

    out_dir.parent.mkdir(parents=True, exist_ok=True)
    passages.save_to_disk(str(out_dir))
    print(f"Saved {len(passages)} passages to {out_dir}")


if __name__ == "__main__":
    main()
