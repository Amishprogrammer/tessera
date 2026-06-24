"""Entropy backends: the final byte-level compressor applied to a transformed
block. tessera's job is the *modeling* transform (delta / XOR / RLE / bin); the
backend just entropy-codes the residual stream.

Default is stdlib ``lzma`` (xz) — strong ratio, zero external dependency, and a
fair baseline (the Elf paper reports it "matches Xz"). ``zstd`` is used if the
optional ``zstandard`` package is installed. A backend id is stored in the
container header so the decoder reproduces the exact backend.
"""
import lzma
import zlib

# Stable on-disk ids. Never renumber — old blobs depend on these.
BACKEND_IDS = {"none": 0, "zlib": 1, "lzma": 2, "zstd": 3}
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

try:  # optional, faster, content-size embedded so decompress() needs no length
    import zstandard as _zstd

    _zc = _zstd.ZstdCompressor(level=19)
    _zd = _zstd.ZstdDecompressor()
    _C["zstd"] = lambda b: _zc.compress(b)
    _D["zstd"] = lambda b: _zd.decompress(b)
    HAS_ZSTD = True
except Exception:  # pragma: no cover - depends on optional install
    HAS_ZSTD = False


def available():
    """Backend names usable in this environment, in id order."""
    return [name for name in BACKEND_IDS if name in _C]


def squeeze(b, backend=DEFAULT):
    return _C[backend](b)


def unsqueeze(b, backend=DEFAULT):
    return _D[backend](b)
