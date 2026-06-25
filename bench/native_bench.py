"""Pure-Python vs native kernels, encode + decode throughput.

Two backends:
  none  — isolates the transform+selection kernels (no entropy stage), where the
          native core wins big (Rust loop + entropy-estimate selection vs a
          Python loop calling zlib per candidate).
  lzma  — the real ratio path; here the xz pass dominates wall-clock, so the
          end-to-end speedup is capped by entropy, not the kernels.

Run:  python bench/native_bench.py
"""
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(__file__))

from datasets import make  # noqa: E402

import tessera.api as api  # noqa: E402
from tessera import compress, decompress  # noqa: E402


def timed(cols, native, backend):
    api.USE_NATIVE = native
    t0 = time.perf_counter()
    blob = compress(cols, backend=backend)
    t1 = time.perf_counter()
    out = decompress(blob)
    t2 = time.perf_counter()
    for a, b in zip(cols, out):
        assert a.tobytes() == b.tobytes(), "roundtrip failed"
    return (t1 - t0), (t2 - t1)


def main():
    ds = make()
    for backend in ("none", "lzma"):
        print(f"\nbackend = {backend}   (MB/s; higher better)\n")
        hdr = f"{'dataset':20}{'enc pure':>10}{'enc nat':>10}{'enc x':>8}{'dec pure':>10}{'dec nat':>10}{'dec x':>8}"
        print(hdr)
        print("-" * len(hdr))
        for name, cols in ds.items():
            mb = sum(np.ascontiguousarray(c).nbytes for c in cols) / 1e6
            ep, dp = timed(cols, False, backend)
            en, dn = timed(cols, True, backend)
            print(
                f"{name:20}{mb/ep:>9.0f} {mb/en:>9.0f} {ep/en:>6.1f}x"
                f"{mb/dp:>9.0f} {mb/dn:>9.0f} {dp/dn:>6.1f}x"
            )
    api.USE_NATIVE = api._native is not None


if __name__ == "__main__":
    main()
