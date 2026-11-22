from datasets import Dataset, load_dataset

from search_engine.config import ROOT, load_config
from search_engine.passages import split_article


def main(lang="en"):
    cfg = load_config()
    ds_cfg = cfg["datasets"][lang]
    p_cfg = cfg["passages"]
    out_dir = ROOT / ds_cfg["passages_dir"]

    ds = load_dataset(ds_cfg["hf_name"], ds_cfg["hf_config"],
                      split="train", streaming=True)

    rows = []
    n_articles = 0
    for article in ds.take(ds_cfg["n_articles"]):
        n_articles += 1
        passages = split_article(
            article["text"],
            target_words=p_cfg["target_words"],
            min_paragraph_words=p_cfg["min_paragraph_words"],
            max_words=p_cfg["max_words"],
        )
        for text in passages:
            rows.append({
                "article_id": article["id"],
                "title": article["title"],
                "text": text,
            })
        if n_articles % 1000 == 0:
            print(f"{n_articles} articles -> {len(rows)} passages")

    print(f"Done: {n_articles} articles -> {len(rows)} passages "
          f"({len(rows) / n_articles:.1f} per article)")

    out_dir.parent.mkdir(parents=True, exist_ok=True)
    Dataset.from_list(rows).save_to_disk(str(out_dir))
    print(f"Saved to {out_dir}")


if __name__ == "__main__":
    main()