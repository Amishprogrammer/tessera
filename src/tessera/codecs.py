"""Reversible per-block transforms (the "kernels").

Each encoder maps a 1-D block (int64 or float64) to a pre-entropy byte payload;
each decoder inverts it exactly (bit-for-bit, including -0.0 / NaN, because
floats are handled via their uint64 bit pattern). These functions are the hot
path and the designated port target for the Phase-2 native (Rust) core — keep
them pure and free of container concerns.

Codecs:
  RAW            passthrough bit pattern (always-correct fallback)
  DELTA          first-order delta of integers
  DELTA_OF_DELTA second-order delta (Gorilla-style timestamps)
  XOR            XOR of consecutive float bit-patterns (Gorilla/Chimp family)
  RLE            run-length over 64-bit values (constant-heavy data)
"""
import struct

import numpy as np

RAW, DELTA, DELTA_OF_DELTA, XOR, RLE = 0, 1, 2, 3, 4


# --------------------------------------------------------------------------- #
# encoders: block -> raw bytes
# --------------------------------------------------------------------------- #
def enc_raw(blk):
    return np.ascontiguousarray(blk).tobytes()


def enc_delta(blk):
    d = blk.astype(np.int64, copy=True)
    d[1:] = blk[1:] - blk[:-1]
    return d.tobytes()


def enc_dod(blk):
    d = blk.astype(np.int64, copy=True)
    d[1:] = blk[1:] - blk[:-1]
    dd = d.copy()
    dd[1:] = d[1:] - d[:-1]
    return dd.tobytes()


def enc_xor(blk):
    u = np.ascontiguousarray(blk).view(np.uint64)
    x = u.copy()
    x[1:] = u[1:] ^ u[:-1]
    return x.tobytes()


def enc_rle(blk):
    u = np.ascontiguousarray(blk).view(np.uint64)
    n = len(u)
    if n == 0:
        return struct.pack("<I", 0)
    change = np.empty(n, dtype=bool)
    change[0] = True
    np.not_equal(u[1:], u[:-1], out=change[1:])
    idx = np.flatnonzero(change)
    values = u[idx]
    # int64 counts: np.repeat refuses to safe-cast uint64 repeat counts
    counts = np.diff(np.append(idx, n)).astype(np.int64)
    return struct.pack("<I", len(values)) + values.tobytes() + counts.tobytes()


# --------------------------------------------------------------------------- #
# decoders: raw bytes -> block (dtype, n known from the container)
# --------------------------------------------------------------------------- #
def dec_raw(raw, dtype, n):
    return np.frombuffer(raw, dtype=dtype, count=n).copy()


def dec_delta(raw, dtype, n):
    d = np.frombuffer(raw, dtype=np.int64, count=n)
    return np.cumsum(d, dtype=np.int64).astype(dtype, copy=False)


def dec_dod(raw, dtype, n):
    dd = np.frombuffer(raw, dtype=np.int64, count=n)
    d = np.cumsum(dd, dtype=np.int64)
    return np.cumsum(d, dtype=np.int64).astype(dtype, copy=False)


def dec_xor(raw, dtype, n):
    x = np.frombuffer(raw, dtype=np.uint64, count=n)
    u = np.bitwise_xor.accumulate(x)
    return u.view(dtype).copy()


def dec_rle(raw, dtype, n):
    (nv,) = struct.unpack_from("<I", raw, 0)
    off = 4
    values = np.frombuffer(raw, dtype=np.uint64, count=nv, offset=off)
    off += 8 * nv
    counts = np.frombuffer(raw, dtype=np.int64, count=nv, offset=off)
    return np.repeat(values, counts).view(dtype).copy()


ENCODERS = {
    RAW: enc_raw,
    DELTA: enc_delta,
    DELTA_OF_DELTA: enc_dod,
    XOR: enc_xor,
    RLE: enc_rle,
}
DECODERS = {
    RAW: dec_raw,
    DELTA: dec_delta,
    DELTA_OF_DELTA: dec_dod,
    XOR: dec_xor,
    RLE: dec_rle,
}

# Candidate codecs per dtype. RAW is always included so the router can never do
# worse than the entropy backend alone.
INT_CANDS = [DELTA_OF_DELTA, DELTA, RLE, RAW]
FLOAT_CANDS = [XOR, RLE, RAW]
