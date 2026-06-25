"""Native-kernel tests: every encode/decode path combination must round-trip
bit-exactly, and blobs must be portable between the native and pure paths."""
import numpy as np
import pytest

pytest.importorskip("tessera._native")

import tessera.api as api  # noqa: E402
from tessera import compress, decompress  # noqa: E402

rng = np.random.default_rng(1)

CASES = {
    "counter": [np.arange(4000, dtype=np.int64) * 3 + 5],
    "ts_sine": [(1_700_000_000 + np.arange(4000) * 60).astype(np.int64), np.sin(np.arange(4000) / 40.0)],
    "sparse": [np.where(rng.random(4000) < 0.03, rng.random(4000), 0.0)],
    "neg0_nan": [np.array([0.0, -0.0, np.nan, 2.0, -0.0])],
    "tiny": [np.array([7], dtype=np.int64)],
    "bounded": [rng.integers(0, 1000, 4000).astype(np.int64)],  # triggers FOR on the pure path
}


def _with_native(flag, fn):
    old = api.USE_NATIVE
    api.USE_NATIVE = flag
    try:
        return fn()
    finally:
        api.USE_NATIVE = old


def test_ans_codec_is_selected():
    """A low-cardinality counter should pick an ANS codec (ids 7-10)."""
    import struct

    from tessera.entropy import ID_BACKENDS, unsqueeze

    v = np.cumsum(rng.integers(1, 4, 50_000)).astype(np.int64)
    blob = compress([v])
    off = 6
    bid, ncol = blob[off], blob[off + 1]
    off += 2 + ncol
    inner = unsqueeze(bytes(blob[off:]), ID_BACKENDS[bid])
    _n, nblk, _bs = struct.unpack_from("<III", inner, 0)
    used = {inner[12 + k * 5] for k in range(ncol * nblk)}
    assert used & {7, 8, 9, 10}, f"no ANS codec used: {used}"
    assert decompress(blob)[0].tobytes() == v.tobytes()


@pytest.mark.parametrize("name", list(CASES))
@pytest.mark.parametrize("enc_native,dec_native", [(True, True), (False, False), (True, False), (False, True)])
def test_cross_path_roundtrip(name, enc_native, dec_native):
    cols = [np.ascontiguousarray(c) for c in CASES[name]]
    blob = _with_native(enc_native, lambda: compress(cols))
    out = _with_native(dec_native, lambda: decompress(blob))
    assert len(out) == len(cols)
    for a, b in zip(cols, out):
        assert a.dtype == b.dtype and a.tobytes() == b.tobytes()
