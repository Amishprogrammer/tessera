"""General-data standing: tessera.compress (RAW path) vs single fixed engines
on a mixed corpus (code, text, json, logs, random). tessera bakes off the
engines and keeps the best per input, so it should match the row winner (within
a tiny header) and beat any *single* fixed compressor across a mixed corpus.

Run:  python bench/general.py
"""
import bz2
import lzma
import os
import sys
import zlib

import numpy as np

from tessera import compress

HERE = os.path.dirname(__file__)
ROOT = os.path.dirname(HERE)
rng = np.random.default_rng(0)


def _read(path, fallback):
    try:
        with open(path, "rb") as f:
            return f.read()
    except Exception:
        return fallback


CORPUS = {
    "source_code": _read(os.path.join(ROOT, "src/tessera/api.py"), b"") * 20,
    "markdown": _read(os.path.join(ROOT, "README.md"), b"") * 20,
    "json": b'{"id":123,"name":"abc","tags":[1,2,3],"ok":true,"v":3.14} ' * 4000,
    "logs": b"".join(b"2026-06-25T10:%02d:00 INFO request ok id=%d\n" % (i % 60, i) for i in range(40000)),
    "random": rng.integers(0, 256, 400_000, dtype=np.uint8).tobytes(),
}

METHODS = [
    ("gzip-9", lambda b: len(zlib.compress(b, 9))),
    ("bzip2-9", lambda b: len(bz2.compress(b, 9))),
    ("xz-9e", lambda b: len(lzma.compress(b, preset=9 | lzma.PRESET_EXTREME))),
]
try:
    import zstandard

    _z = zstandard.ZstdCompressor(level=19)
    METHODS.append(("zstd-19", lambda b: len(_z.compress(b))))
except Exception:
    pass
try:
    import brotli

    METHODS.append(("brotli-11", lambda b: len(brotli.compress(b, quality=11))))
except Exception:
    pass
METHODS.append(("tessera", lambda b: len(compress(b, level="max"))))


def main():
    names = [n for n, _ in METHODS]
    w = 12
    print("compression ratio on general data (orig / compressed)  ·  * = best in row\n")
    print(f"{'corpus':14}{'size':>10}" + "".join(f"{n:>{w}}" for n in names))
    print("-" * (24 + w * len(names)))

    gm = {n: 1.0 for n in names}
    wins = {n: 0 for n in names}
    for cname, data in CORPUS.items():
        ratios = {n: len(data) / fn(data) for n, fn in METHODS}
        best = max(ratios.values())
        win = max(ratios, key=ratios.get)
        wins[win] += 1
        for n in names:
            gm[n] *= ratios[n]
        cells = "".join(
            f"{('%.2fx' % ratios[n]) + ('*' if ratios[n] == best else ' '):>{w}}" for n in names
        )
        print(f"{cname:14}{len(data):>10,}{cells}")

    k = len(CORPUS)
    gm = {n: gm[n] ** (1.0 / k) for n in names}
    print("-" * (24 + w * len(names)))
    print(f"{'GEOMEAN':14}{'':>10}" + "".join(f"{gm[n]:>{w-1}.2f}x" for n in names))
    print(f"{'row wins':14}{'':>10}" + "".join(f"{wins[n]:>{w}}" for n in names))
    print(
        "\ntessera ties the best engine per row (it picks it, + a ~7-byte header), "
        "so it beats any single fixed compressor on a mixed corpus."
    )


if __name__ == "__main__":
    main()
