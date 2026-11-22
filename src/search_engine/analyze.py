import spacy
import Stemmer
from spacy.lang.en.stop_words import STOP_WORDS

ANALYZER_ID = "en-spacy-snowball-stop"   # saved in meta.json next to every index
MAX_TOKEN_LEN = 40

_tokenizer = spacy.blank("en").tokenizer  # rule-based tokenizer, no model download
_stemmer = Stemmer.Stemmer("english")     # Snowball English stemmer


def analyze(text):
    """Turn raw text into a list of terms: tokenize, lowercase, drop stopwords, stem."""
    if not text:
        return []
    words = []
    for token in _tokenizer(text):
        word = token.text.lower()
        if not word.isalnum():            # punctuation, spaces, "'s"
            continue
        if len(word) > MAX_TOKEN_LEN or word in STOP_WORDS:
            continue
        words.append(word)
    return _stemmer.stemWords(words)