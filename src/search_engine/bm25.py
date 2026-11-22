import math


def idf(n_docs, df):
    """Inverse document frequency: rare terms get a higher weight."""
    return math.log(1 + (n_docs - df + 0.5) / (df + 0.5))


def term_score(tf, doc_len, avg_len, idf_value, k1=1.2, b=0.75):
    """BM25 contribution of one term in one document."""
    length_factor = 1 - b + b * doc_len / avg_len
    return idf_value * tf * (k1 + 1) / (tf + k1 * length_factor)