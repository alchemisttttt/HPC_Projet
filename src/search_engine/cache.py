"""Posting-list caches for the compressed index.

    C0  NoCache          every access decodes the list again
    C1  LRUCache         evicts the least recently used list
    C2  SLRUCache        Segmented LRU: probation + protected segments
                         (a list must be hit twice to be protected -> scan resistant)
    C3  WTinyLFUCache    W-TinyLFU (Caffeine): small LRU window + SLRU main space,
                         with a TinyLFU admission filter (Count-Min Sketch of frequencies)

All caches are bounded in BYTES (posting lists have very different sizes) and
share the same interface: get(key) -> value | None, put(key, value, size).
"""
from collections import OrderedDict

import numpy as np


class CacheStats:
    def __init__(self):
        self.hits = self.misses = 0
        self.hit_bytes = self.miss_bytes = 0
        self.evictions = self.rejections = 0

    @property
    def hit_rate(self):
        n = self.hits + self.misses
        return self.hits / n if n else 0.0

    @property
    def byte_hit_rate(self):
        n = self.hit_bytes + self.miss_bytes
        return self.hit_bytes / n if n else 0.0


class _Segment:
    """An LRU list of (key -> (value, size)) with a byte budget."""

    def __init__(self, capacity):
        self.capacity = capacity
        self.used = 0
        self.items = OrderedDict()            # first = least recently used

    def __contains__(self, key):
        return key in self.items

    def add(self, key, value, size):          # inserted as most recently used
        self.items[key] = (value, size)
        self.used += size

    def touch(self, key):
        self.items.move_to_end(key)
        return self.items[key][0]

    def remove(self, key):
        value, size = self.items.pop(key)
        self.used -= size
        return value, size

    def lru_key(self):
        return next(iter(self.items)) if self.items else None

    def pop_lru(self):
        key, (value, size) = self.items.popitem(last=False)
        self.used -= size
        return key, value, size

    def over(self):
        return self.used > self.capacity


class BaseCache:
    name = "base"

    def __init__(self, capacity_bytes):
        self.capacity = int(capacity_bytes)
        self.stats = CacheStats()

    def _hit(self, size):
        self.stats.hits += 1
        self.stats.hit_bytes += size

    def _miss(self):
        self.stats.misses += 1

    def record_miss_bytes(self, size):
        self.stats.miss_bytes += size

    @property
    def used(self):
        raise NotImplementedError

    def __len__(self):
        raise NotImplementedError


# ------------------------------------------------------------------ C0
class NoCache(BaseCache):
    name = "C0 no cache"

    def __init__(self, capacity_bytes=0):
        super().__init__(0)

    def get(self, key):
        self._miss()
        return None

    def put(self, key, value, size):
        pass

    used = 0

    def __len__(self):
        return 0


# ------------------------------------------------------------------ C1
class LRUCache(BaseCache):
    name = "C1 LRU"

    def __init__(self, capacity_bytes):
        super().__init__(capacity_bytes)
        self.seg = _Segment(self.capacity)

    def get(self, key):
        if key in self.seg:
            value = self.seg.touch(key)
            self._hit(self.seg.items[key][1])
            return value
        self._miss()
        return None

    def put(self, key, value, size):
        if size > self.capacity or key in self.seg:
            return
        self.seg.add(key, value, size)
        while self.seg.over():
            self.seg.pop_lru()
            self.stats.evictions += 1

    @property
    def used(self):
        return self.seg.used

    def __len__(self):
        return len(self.seg.items)


# ------------------------------------------------------------------ C2
class SLRUCache(BaseCache):
    """New lists enter `probation`; a hit there promotes them to `protected`.
    When protected is full, its LRU list is demoted back to probation (MRU end).
    Evictions only come from probation."""
    name = "C2 Segmented LRU"

    def __init__(self, capacity_bytes, protected_ratio=0.8):
        super().__init__(capacity_bytes)
        self.protected = _Segment(int(self.capacity * protected_ratio))
        self.probation = _Segment(self.capacity - self.protected.capacity)

    @property
    def used(self):
        return self.protected.used + self.probation.used

    def __len__(self):
        return len(self.protected.items) + len(self.probation.items)

    def _contains(self, key):
        return key in self.protected or key in self.probation

    def _promote(self, key):
        value, size = self.probation.remove(key)
        self.protected.add(key, value, size)
        while self.protected.over():               # demote, never lose it directly
            k, v, s = self.protected.pop_lru()
            self.probation.add(k, v, s)
        return value

    def get(self, key):
        if key in self.protected:
            self._hit(self.protected.items[key][1])
            return self.protected.touch(key)
        if key in self.probation:
            self._hit(self.probation.items[key][1])
            return self._promote(key)
        self._miss()
        return None

    def _evict_until_fits(self):
        while self.used > self.capacity:
            if self.probation.items:
                self.probation.pop_lru()
            else:
                self.protected.pop_lru()
            self.stats.evictions += 1

    def put(self, key, value, size):
        if size > self.capacity or self._contains(key):
            return
        self.probation.add(key, value, size)
        self._evict_until_fits()


# ------------------------------------------------------------------ C3
class CountMinSketch:
    """Approximate frequency counter (4-bit counters, periodic halving = aging)."""

    PRIME = 2_147_483_647

    def __init__(self, width=1 << 16, depth=4, sample_size=None, seed=42):
        self.width = 1 << int(np.ceil(np.log2(width)))
        self.mask = self.width - 1
        self.table = np.zeros((depth, self.width), dtype=np.uint8)
        rng = np.random.default_rng(seed)
        self.a = rng.integers(1, self.PRIME, depth).tolist()
        self.b = rng.integers(0, self.PRIME, depth).tolist()
        self.sample_size = sample_size or 10 * self.width
        self.additions = 0

    def _cols(self, key):
        h = hash(key)
        return [((a * h + b) % self.PRIME) & self.mask for a, b in zip(self.a, self.b)]

    def increment(self, key):
        for row, col in enumerate(self._cols(key)):
            if self.table[row, col] < 15:
                self.table[row, col] += 1
        self.additions += 1
        if self.additions >= self.sample_size:      # aging: halve every counter
            self.table >>= 1
            self.additions //= 2

    def estimate(self, key):
        return min(int(self.table[row, col]) for row, col in enumerate(self._cols(key)))


class WTinyLFUCache(BaseCache):
    """Window LRU (1%) -> TinyLFU admission -> main SLRU (99%).
    A list leaving the window enters the main space only if it is accessed
    more often (sketch estimate) than the main space's eviction victim."""
    name = "C3 W-TinyLFU"

    def __init__(self, capacity_bytes, window_ratio=0.01, protected_ratio=0.8,
                 sketch_width=1 << 16):
        super().__init__(capacity_bytes)
        window_cap = max(1, int(self.capacity * window_ratio))
        main_cap = self.capacity - window_cap
        self.window = _Segment(window_cap)
        self.protected = _Segment(int(main_cap * protected_ratio))
        self.probation = _Segment(main_cap - self.protected.capacity)
        self.main_capacity = main_cap
        self.sketch = CountMinSketch(width=sketch_width)

    @property
    def used(self):
        return self.window.used + self.protected.used + self.probation.used

    def __len__(self):
        return len(self.window.items) + len(self.protected.items) + len(self.probation.items)

    def _main_used(self):
        return self.protected.used + self.probation.used

    def _contains(self, key):
        return key in self.window or key in self.protected or key in self.probation

    def get(self, key):
        self.sketch.increment(key)                  # every access counts
        for seg in (self.window, self.protected):
            if key in seg:
                self._hit(seg.items[key][1])
                return seg.touch(key)
        if key in self.probation:
            self._hit(self.probation.items[key][1])
            value, size = self.probation.remove(key)
            self.protected.add(key, value, size)
            while self.protected.over():
                k, v, s = self.protected.pop_lru()
                self.probation.add(k, v, s)
            return value
        self._miss()
        return None

    def _victim_segment(self):
        if self.probation.items:
            return self.probation
        return self.protected if self.protected.items else None

    def _admit(self, key, value, size):
        """Candidate leaving the window: admit to main or drop it."""
        if size > self.main_capacity:
            self.stats.rejections += 1
            return
        cand_freq = self.sketch.estimate(key)
        while self._main_used() + size > self.main_capacity:
            seg = self._victim_segment()
            victim = seg.lru_key()
            if cand_freq <= self.sketch.estimate(victim):
                self.stats.rejections += 1          # candidate loses: dropped
                return
            seg.pop_lru()
            self.stats.evictions += 1
        self.probation.add(key, value, size)

    def put(self, key, value, size):
        if size > self.capacity or self._contains(key):
            return
        self.window.add(key, value, size)
        while self.window.over():
            k, v, s = self.window.pop_lru()
            self._admit(k, v, s)


POLICIES = {
    "C0": NoCache,
    "C1": LRUCache,
    "C2": SLRUCache,
    "C3": WTinyLFUCache,
}


def make_cache(policy, capacity_bytes):
    return POLICIES[policy](capacity_bytes)
