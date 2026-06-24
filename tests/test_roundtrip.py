"""Round-trip correctness: every codec/backend combination must be bit-exact,
including -0.0 and NaN (so we compare raw bytes, not == )."""
import numpy as np
import pytest

from tessera import decode, encode
from tessera.entropy import available

rng = np.random.default_rng(0)

CASES = {
    "counter": [np.arange(5000, dtype=np.int64) * 7 + 1000],
    "regular_ts": [(1_700_000_000 + np.arange(5000) * 60).astype(np.int64)],
    "noisy_sine": [(np.sin(np.arange(5000) / 50.0) + rng.normal(0, 0.01, 5000))],
    "sparse": [np.where(rng.random(5000) < 0.02, rng.random(5000), 0.0)],
    "constant": [np.full(5000, 3.14, dtype=np.float64)],
    "random": [rng.random(5000)],
    "with_neg_zero_nan": [np.array([0.0, -0.0, np.nan, 1.5, -0.0, np.nan])],
    "tiny": [np.array([42], dtype=np.int64)],
    "two_col": [
        (1_700_000_000 + np.arange(3000) * 60).astype(np.int64),
        np.sin(np.arange(3000) / 30.0),
    ],
}


def _bitexact(a, b):
    assert a.dtype == b.dtype, (a.dtype, b.dtype)
    assert a.tobytes() == b.tobytes()


@pytest.mark.parametrize("exhaustive", [True, False])
@pytest.mark.parametrize("backend", available())
@pytest.mark.parametrize("name", list(CASES))
def test_roundtrip(name, backend, exhaustive):
    cols = [np.ascontiguousarray(c, dtype=c.dtype) for c in CASES[name]]
    out = decode(encode(cols, backend=backend, exhaustive=exhaustive))
    assert len(out) == len(cols)
    for a, b in zip(cols, out):
        _bitexact(a, b)


def test_empty():
    out = decode(encode([np.empty(0, dtype=np.int64)]))
    assert out[0].shape == (0,) and out[0].dtype == np.int64


def test_rejects_bad_dtype():
    with pytest.raises(TypeError):
        encode([np.arange(10, dtype=np.int32)])
