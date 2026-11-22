from search_engine.passages import split_article


def make_paragraph(n_words):
    """A paragraph of exactly n_words words, ending with a period."""
    return " ".join(["word"] * (n_words - 1)) + " end."


def test_empty_text():
    assert split_article("") == []


def test_heading_is_dropped():
    p = make_paragraph(20)
    assert split_article("Synopsis\n" + p) == [p]


def test_eight_word_paragraph_is_kept():
    p = make_paragraph(8)
    assert split_article(p) == [p]


def test_line_without_final_period_is_dropped():
    category = "Royal Air Force personnel of World War II Knights Grand Cross"
    p = make_paragraph(20)
    assert split_article(category + "\n" + p) == [p]


def test_passage_closes_at_target():
    p = make_paragraph(50)
    result = split_article(f"{p}\n{p}\n{p}", target_words=80)
    assert len(result) == 2    # first two paragraphs (100 words), then the leftover


def test_huge_paragraph_is_split():
    p = make_paragraph(400)
    result = split_article(p, target_words=80, max_words=150)
    assert len(result) == 5
    assert all(len(r.split()) <= 150 for r in result)


def test_max_words_closes_passage_early():
    p = make_paragraph(100)
    result = split_article(f"{p}\n{p}", target_words=120, max_words=150)
    assert len(result) == 2    # 100 + 100 would pass 150, so the first closes early

def test_tiny_tail_piece_is_merged():
    p = make_paragraph(161)    # would split into 80 + 80 + 1
    result = split_article(p, target_words=80, max_words=150)
    assert len(result) == 2
    assert all(len(r.split()) >= 8 for r in result)