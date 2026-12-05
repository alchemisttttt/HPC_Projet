import time

import numpy as np


class CachedIndex:
    """Wraps a CompressedIndex: decoded posting lists are kept in a cache.
    Works with engine.search() like any index (same attributes + postings())."""

    def __init__(self, index, cache):
        self.index = index
        self.cache = cache
        self.fetch_time = 0.0       # seconds spent getting posting lists (cache or decode)
        self.decode_time = 0.0      # seconds spent decoding on misses

    def __getattr__(self, name):    # lexicon, doc_len, idf, avg_len, n_docs...
        return getattr(self.index, name)

    def postings(self, t):
        start = time.perf_counter()
        value = self.cache.get(t)
        if value is None:
            d0 = time.perf_counter()
            ids, tfs = self.index.postings(t)
            # compact dtypes: 5 bytes per posting in the cache instead of 16
            value = (ids.astype(np.int32), tfs.astype(np.uint8 if tfs.max(initial=0) < 256
                                                      else np.uint16))
            self.decode_time += time.perf_counter() - d0
            size = value[0].nbytes + value[1].nbytes
            self.cache.record_miss_bytes(size)
            self.cache.put(t, value, size)
        self.fetch_time += time.perf_counter() - start
        return value

    def reset_timers(self):
        self.fetch_time = self.decode_time = 0.0
