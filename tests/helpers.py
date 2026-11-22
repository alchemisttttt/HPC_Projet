import random

# the 3-document corpus used for hand calculations
DOCS = [
    "drone flies field",        # terms: drone, fli, field
    "drone battery low",        # terms: drone, batteri, low
    "battery low battery",      # terms: batteri, low, batteri
]

VOCAB = ["drone", "battery", "field", "flying", "low", "apollo", "moon", "landing",
         "war", "state", "river", "engine", "music", "album", "school", "city",
         "team", "season"]


def make_docs(n=300, seed=0):
    """Random documents from a small vocabulary, the same every run."""
    rng = random.Random(seed)
    return [" ".join(rng.choices(VOCAB, k=rng.randint(5, 25))) for _ in range(n)]