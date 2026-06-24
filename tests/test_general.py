"""General (RAW / TEXT) path: arbitrary bytes and str must round-trip, and
incompressible input must never inflate (store-raw fallback)."""
import numpy as np
import pytest

from tessera import compress, decompress

rng = np.random.default_rng(0)

BYTES_CASES = {
    "english": (b"the quick brown fox jumps over the lazy dog. " * 5000),
    "json": (b'{"id":123,"name":"abc","tags":[1,2,3],"ok":true} ' * 3000),
    "zeros": bytes(100_000),
    "random": rng.integers(0, 256, 200_000, dtype=np.uint8).tobytes(),
    "binaryish": bytes(range(256)) * 400,
    "empty": b"",
}


@pytest.mark.parametrize("name", list(BYTES_CASES))
@pytest.mark.parametrize("level", ["max", "fast"])
def test_bytes_roundtrip(name, level):
    data = BYTES_CASES[name]
    out = decompress(compress(data, level=level))
    assert out == data and isinstance(out, bytes)


def test_never_inflates_on_random():
    data = rng.integers(0, 256, 500_000, dtype=np.uint8).tobytes()
    blob = compress(data)
    # store-raw fallback caps overhead at the tiny header
    assert len(blob) <= len(data) + 8


def test_str_roundtrip():
    s = "héllo wörld — unicode ☃ " * 2000
    out = decompress(compress(s))
    assert out == s and isinstance(out, str)


def test_compresses_text_well():
    data = b"repeating log line\n" * 50_000
    assert len(compress(data)) < len(data) // 10


def test_rejects_unsupported():
    with pytest.raises(TypeError):
        compress({"not": "supported"})
