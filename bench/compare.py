"""Head-to-head: tessera vs best-in-class compressors on the same data.

General-purpose byte compressors (gzip/bzip2/zstd/brotli/xz) compress the raw
column bytes. pcodec is the current SOTA *numeric* codec (per-column). tessera
is adaptive-transform + entropy backend. Ratio = original / compressed (higher
is better). Requires the extras:  pip install zstandard brotli pcodec

Run:  python bench/compare.py
"""
import bz2
import lzma
import os
import sys
import zlib

import numpy as np

sys.path.insert(0, os.path.dirname(__file__))

from datasets import make  # noqa: E402

from tessera import encode  # noqa: E402


def rawbytes(cols):
    return b"".join(np.ascontiguousarray(c).tobytes() for c in cols)


METHODS = []


def _register(name, fn):
    METHODS.append((name, fn))


_register("gzip-9", lambda cols: len(zlib.compress(rawbytes(cols), 9)))
_register("bzip2-9", lambda cols: len(bz2.compress(rawbytes(cols), 9)))
_register(
    "xz-9e",
    lambda cols: len(lzma.compress(rawbytes(cols), preset=9 | lzma.PRESET_EXTREME)),
)

try:
    import zstandard

    _zc = zstandard.ZstdCompressor(level=22)
    _register("zstd-22", lambda cols: len(_zc.compress(rawbytes(cols))))
except Exception:
    pass

try:
    import brotli

    _register("brotli-11", lambda cols: len(brotli.compress(rawbytes(cols), quality=11)))
except Exception:
    pass

try:
    from pcodec import ChunkConfig, standalone

    _register(
        "pcodec",
        lambda cols: sum(
            len(standalone.simple_compress(np.ascontiguousarray(c), ChunkConfig()))
            for c in cols
        ),
    )
except Exception:
    pass

_register("tessera+xz", lambda cols: len(encode(cols, backend="lzma")))
try:
    import zstandard as _z  # noqa: F811

    _register("tessera+zstd", lambda cols: len(encode(cols, backend="zstd")))
except Exception:
    pass


def main():
    ds = make()
    names = [n for n, _ in METHODS]
    w = 13
    print("compression ratio (orig / compressed), higher is better  ·  * = best in row\n")
    print(f"{'dataset':20}" + "".join(f"{n:>{w}}" for n in names))
    print("-" * (20 + w * len(names)))

    geomean = {n: 1.0 for n in names}
    wins = {n: 0 for n in names}
    for dsname, cols in ds.items():
        orig = sum(np.ascontiguousarray(c).nbytes for c in cols)
        ratios = {}
        for n, fn in METHODS:
            try:
                ratios[n] = orig / fn(cols)
            except Exception:
                ratios[n] = float("nan")
        best = max((r for r in ratios.values() if r == r), default=0)
        for n in names:
            geomean[n] *= ratios[n] if ratios[n] == ratios[n] else 1.0
        winner = max(ratios, key=lambda n: (ratios[n] if ratios[n] == ratios[n] else -1))
        wins[winner] += 1
        cells = "".join(
            f"{('%.2fx' % ratios[n]) + ('*' if ratios[n] == best else ' '):>{w}}"
            for n in names
        )
        print(f"{dsname:20}{cells}")

    k = len(ds)
    print("-" * (20 + w * len(names)))
    gm = {n: geomean[n] ** (1.0 / k) for n in names}
    print(f"{'GEOMEAN':20}" + "".join(f"{gm[n]:>{w-1}.2f}x" for n in names))
    print(f"{'row wins':20}" + "".join(f"{wins[n]:>{w}}" for n in names))

    ranked = sorted(names, key=lambda n: gm[n], reverse=True)
    print("\nRanking by geomean ratio:")
    for i, n in enumerate(ranked, 1):
        print(f"  {i}. {n:14} {gm[n]:.2f}x")


if __name__ == "__main__":
    main()
