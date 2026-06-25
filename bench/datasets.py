"""Synthetic datasets spanning the compressibility spectrum the research found:
from near-incompressible random floats (~1.16x ceiling) to constant-heavy /
sparse data (10-48x). All deterministic via a fixed seed.
"""
import numpy as np


def make(n=200_000, seed=0):
    rng = np.random.default_rng(seed)
    ts = (1_700_000_000 + np.arange(n) * 60).astype(np.int64)
    return {
        # regular cadence + smooth metric: delta-of-delta + XOR should shine
        "regular_ts + sine": [
            ts,
            (100 + 50 * np.sin(np.arange(n) / 100.0) + rng.normal(0, 0.5, n)),
        ],
        # monotonic integer counter (e.g. bytes-served): delta-of-delta
        "monotonic_counter": [np.cumsum(rng.integers(1, 4, n)).astype(np.int64)],
        # bounded random ints (e.g. status codes / small ids): non-sequential, so
        # delta is useless and the high bytes are zero -- frame-of-reference wins
        "bounded_ints": [rng.integers(0, 1000, n).astype(np.int64)],
        # mostly-zero with rare spikes: RLE territory
        "sparse_floats": [np.where(rng.random(n) < 0.01, rng.random(n) * 1000, 0.0)],
        # one dominant value, occasional changes: RLE + entropy
        "constant_heavy": [np.where(rng.random(n) < 0.05, rng.random(n), 7.0)],
        # incompressible control: nothing should beat ~1x (sanity check)
        "random_floats": [rng.random(n)],
    }
