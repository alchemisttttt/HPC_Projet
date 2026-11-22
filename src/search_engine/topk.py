import numpy as np


def top_k(scores, k):
    """Best k entries with score > 0, as [(doc_id, score)].
    Order: higher score first, equal scores by lower doc ID."""
    candidates = np.flatnonzero(scores > 0)
    if candidates.size == 0 or k <= 0:
        return []
    values = scores[candidates]
    if candidates.size > k:
        # keep everything that ties with the k-th best score, so ties are resolved exactly
        threshold = np.partition(values, candidates.size - k)[candidates.size - k]
        keep = values >= threshold
        candidates, values = candidates[keep], values[keep]
    order = np.lexsort((candidates, -values))[:k]
    return [(int(candidates[i]), float(values[i])) for i in order]