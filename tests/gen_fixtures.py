#!/usr/bin/env python3
"""Emit golden TSRA blobs + sidecars from the CURRENT installed `tessera` build.

For each case we write into tests/fixtures/:
  <name>.tsr        — the compressed blob (must decode BIT-EXACT in tessera-core)
  <name>.orig       — the original payload bytes (raw, little-endian); for
                      numeric this is the columns concatenated in order
  <name>.json       — manifest describing how to interpret <name>.orig:
      bytes:   {"kind":"bytes"}
      text:    {"kind":"text"}            (orig is the utf-8 bytes)
      numeric: {"kind":"numeric","cols":[{"code":0|1,"n":<len>}, ...]}

Storing raw originals (not hex) keeps the corpus compact and bit-exact.
Run with the venv python:  .venv/bin/python tests/gen_fixtures.py
"""
import json
import os
import sys

import numpy as np

import tessera

HERE = os.path.dirname(os.path.abspath(__file__))
FIX = os.path.join(HERE, "fixtures")
os.makedirs(FIX, exist_ok=True)

sys.path.insert(0, os.path.dirname(HERE))
import bench.datasets as ds  # noqa: E402

try:
    import tessera._native  # noqa: F401

    NATIVE = True
except Exception:
    NATIVE = False


def _code(arr):
    if arr.dtype == np.int64:
        return 0
    if arr.dtype == np.float64:
        return 1
    raise TypeError(f"unexpected dtype {arr.dtype}")


def _write(name, tsr, orig, manifest):
    with open(os.path.join(FIX, f"{name}.tsr"), "wb") as f:
        f.write(tsr)
    with open(os.path.join(FIX, f"{name}.orig"), "wb") as f:
        f.write(orig)
    with open(os.path.join(FIX, f"{name}.json"), "w") as f:
        json.dump(manifest, f)


def write_bytes(name, data):
    blob = tessera.compress(data)
    assert tessera.decompress(blob) == data, f"py self-check failed for {name}"
    _write(name, blob, bytes(data), {"kind": "bytes"})
    print(f"  {name:28s} bytes  in={len(data):8d} blob={len(blob):8d}")


def write_text(name, s):
    blob = tessera.compress(s)
    assert tessera.decompress(blob) == s, f"py self-check failed for {name}"
    _write(name, blob, s.encode("utf-8"), {"kind": "text"})
    print(f"  {name:28s} text   bytes={len(s.encode()):7d} blob={len(blob):8d}")


def write_numeric(name, cols):
    cols = [np.ascontiguousarray(c) for c in cols]
    blob = tessera.compress(cols)
    out = tessera.decompress(blob)
    for a, b in zip(cols, out):
        assert a.dtype == b.dtype and a.tobytes() == b.tobytes(), f"py self-check {name}"
    orig = b"".join(c.tobytes() for c in cols)
    manifest = {"kind": "numeric", "cols": [{"code": _code(c), "n": int(len(c))} for c in cols]}
    _write(name, blob, orig, manifest)
    raw = sum(c.nbytes for c in cols)
    print(f"  {name:28s} numeric raw={raw:8d} blob={len(blob):8d} ratio={raw/len(blob):.2f}")


def main():
    print(f"native kernels: {'ON' if NATIVE else 'OFF'}  (golden blobs encoded with this)")
    print("fixtures ->", FIX)

    write_bytes("raw_bytes", bytes(range(256)) * 40 + b"the quick brown fox " * 30)
    write_text("text_hello", "tessera: general-purpose compression — 你好, world! " * 50)

    n = 100_000
    ts = (1_700_000_000 + np.arange(n) * 60).astype(np.int64)
    vals = 100 + 50 * np.sin(np.arange(n) / 100.0)
    write_numeric("readme_numeric", [ts, vals])

    data = ds.make()
    safe = {
        "regular_ts + sine": "ds_regular_ts_sine",
        "monotonic_counter": "ds_monotonic_counter",
        "bounded_ints": "ds_bounded_ints",
        "sparse_floats": "ds_sparse_floats",
        "constant_heavy": "ds_constant_heavy",
        "random_floats": "ds_random_floats",
    }
    for k, cols in data.items():
        write_numeric(safe[k], cols)

    print("done.")


if __name__ == "__main__":
    main()
