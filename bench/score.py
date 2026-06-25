"""Single objective for the optimize loop: geomean compression ratio over the
numeric suite vs pcodec, plus a hard round-trip check. Run: python bench/score.py
"""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(__file__))

from datasets import make  # noqa: E402

from tessera import compress, decompress  # noqa: E402

try:
    from pcodec import ChunkConfig, standalone

    def pco(cols):
        return sum(len(standalone.simple_compress(np.ascontiguousarray(c), ChunkConfig())) for c in cols)
except Exception:
    pco = None


def main():
    ds = make()
    gt, gp, ok = 1.0, 1.0, True
    print(f"{'dataset':20}{'tessera':>10}{'pcodec':>10}{'t/p':>7}")
    for name, cols in ds.items():
        orig = sum(np.ascontiguousarray(c).nbytes for c in cols)
        blob = compress(cols)
        good = all(a.tobytes() == b.tobytes() for a, b in zip(cols, decompress(blob)))
        ok = ok and good
        tr = orig / len(blob)
        pr = (orig / pco(cols)) if pco else float("nan")
        gt *= tr
        gp *= pr
        flag = "" if good else "  *** ROUNDTRIP FAIL ***"
        print(f"{name:20}{tr:>9.2f}x{pr:>9.2f}x{tr / pr:>6.0%}{flag}")
    k = len(ds)
    gt **= 1 / k
    gp **= 1 / k
    print(f"{'GEOMEAN':20}{gt:>9.2f}x{gp:>9.2f}x{gt / gp:>6.0%}")
    print(f"ROUNDTRIP: {'OK' if ok else 'FAIL'}   SCORE(geomean tessera)={gt:.4f}")


if __name__ == "__main__":
    main()
