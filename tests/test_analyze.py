from search_engine.analyze import analyze


def test_empty_text():
    assert analyze("") == []


def test_stopwords_are_dropped():
    assert analyze("the and of") == []


def test_punctuation_and_case_are_ignored():
    assert analyze("Hello, World!") == analyze("hello world")
    assert len(analyze("Hello, World!")) == 2


def test_stemming_matches_word_forms():
    assert analyze("runs") == analyze("running")
    assert analyze("Drones") == analyze("drone")


def test_hyphen_splits_words():
    assert analyze("nation-states") == analyze("nation states")


def test_numbers_are_kept():
    assert "1954" in analyze("in 1954")