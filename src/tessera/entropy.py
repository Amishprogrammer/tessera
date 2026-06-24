"""Entropy backends: the byte-level compressors tessera can use, either as the
final stage of the numeric pipeline or as the engine for the general (RAW) path.

stdlib ``zlib`` and ``lzma`` are always present; ``zstd`` (zstandard) and
``brotli`` are used if installed. A backend id is stored in the container so the
decoder reproduces the exact engine. ``none`` means "stored uncompressed" — used
when nothing beats the original (so tessera never inflates data).
"""
import lzma
import zlib

# Stable on-disk ids. Never renumber — blobs depend on these.
BACKEND_IDS = {"none": 0, "zlib": 1, "lzma": 2, "zstd": 3, "brotli": 4}
ID_BACKENDS = {v: k for k, v in BACKEND_IDS.items()}

DEFAULT = "lzma"


def _lzma_c(b):
    return lzma.compress(b, format=lzma.FORMAT_XZ, preset=9 | lzma.PRESET_EXTREME)


_C = {
    "none": lambda b: bytes(b),
    "zlib": lambda b: zlib.compress(b, 9),
    "lzma": _lzma_c,
}
_D = {
    "none": lambda b: bytes(b),
    "zlib": lambda b: zlib.decompress(b),
    "lzma": lambda b: lzma.decompress(b),
}

try:
    import zstandard as _zstd

    _zc = _zstd.ZstdCompressor(level=19)
    _zd = _zstd.ZstdDecompressor()
    _C["zstd"] = lambda b: _zc.compress(b)
    _D["zstd"] = lambda b: _zd.decompress(b)
except Exception:  # pragma: no cover
    pass

try:
    import brotli as _brotli

    _C["brotli"] = lambda b: _brotli.compress(b, quality=11)
    _D["brotli"] = lambda b: _brotli.decompress(b)
except Exception:  # pragma: no cover
    pass


def available():
    """Backend names usable in this environment, in id order."""
    return [name for name in BACKEND_IDS if name in _C]


def raw_candidates(level="max"):
    """Engines the general (RAW) path bakes off against, best-ratio first.

    ``max`` tries the strongest available engines (slow, best ratio); ``fast``
    sticks to quick ones. ``none`` (store) is always the implicit floor.
    """
    order = ["zstd", "zlib"] if level == "fast" else ["lzma", "brotli", "zstd", "zlib"]
    return [b for b in order if b in _C]


def squeeze(b, backend=DEFAULT):
    return _C[backend](b)


def unsqueeze(b, backend=DEFAULT):
    return _D[backend](b)
