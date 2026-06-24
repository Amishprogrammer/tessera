"""Compare tessera (adaptive transform + entropy backend) against the same
entropy backend with NO transform (raw bytes). The delta is the value the
modeling transforms add — the core thesis from the research report.

Run:  python bench/benchmark.py
"""
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(__file__))

from datasets import make  # noqa: E402

from tessera import DEFAULT_BACKEND, decode, encode  # noqa: E402
from tessera.entropy import squeeze  # noqa: E402


def baseline_size(cols, backend):
    raw = b"".join(np.ascontiguousarray(c).tobytes() for c in cols)
    return len(squeeze(raw, backend))


def main(backend=DEFAULT_BACKEND):
    ds = make()
    print(f"tessera benchmark   backend={backend}   block=1024   (synthetic data)\n")
    cols_hdr = (
        f"{'dataset':20}{'orig':>12}{'tessera':>12}{'ratio':>8}"
        f"{'baseline':>12}{'ratio':>8}{'gain':>8}{'enc MB/s':>10}{'dec MB/s':>10}"
    )
    print(cols_hdr)
    print("-" * len(cols_hdr))

    to = tt = tb = 0
    for name, cols in ds.items():
        orig = sum(np.ascontiguousarray(c).nbytes for c in cols)
        t0 = time.perf_counter()
        blob = encode(cols, backend=backend)
        t1 = time.perf_counter()
        out = decode(blob)
        t2 = time.perf_counter()
        for a, b in zip(cols, out):
            assert a.tobytes() == b.tobytes(), f"ROUNDTRIP FAILED: {name}"

        base = baseline_size(cols, backend)
        gain = (base - len(blob)) / base * 100
        enc = orig / (t1 - t0) / 1e6
        dec = orig / (t2 - t1) / 1e6
        print(
            f"{name:20}{orig:>12,}{len(blob):>12,}{orig/len(blob):>7.2f}x"
            f"{base:>12,}{orig/base:>7.2f}x{gain:>+7.1f}%{enc:>10.1f}{dec:>10.1f}"
        )
        to += orig
        tt += len(blob)
        tb += base

    print("-" * len(cols_hdr))
    print(
        f"{'TOTAL':20}{to:>12,}{tt:>12,}{to/tt:>7.2f}x"
        f"{tb:>12,}{to/tb:>7.2f}x{(tb-tt)/tb*100:>+7.1f}%"
    )
    print(
        "\nratio = orig/compressed (higher is better).  "
        "gain = bytes saved vs same backend with no transform."
    )


if __name__ == "__main__":
    main(*(sys.argv[1:2] or []))
