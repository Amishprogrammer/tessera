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

RAW, DELTA, DELTA_OF_DELTA, XOR, RLE, FOR, DELTA_FOR = 0, 1, 2, 3, 4, 5, 6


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


# --------------------------------------------------------------------------- #
# frame-of-reference + bit-packing (the offset-coding core of Pcodec/Sprintz)
# --------------------------------------------------------------------------- #
_U1 = np.uint64(1)
_UMASK = np.uint64(0xFFFFFFFFFFFFFFFF)


def _zigzag(d):  # int64 array -> uint64 array (maps small |x| to small values)
    return (d.view(np.uint64) << _U1) ^ np.where(d < 0, _UMASK, np.uint64(0))


def _unzigzag(z):  # uint64 array -> int64 array
    return (z >> _U1).astype(np.int64) ^ -((z & _U1).astype(np.int64))


def _bitpack(vals, bits):  # vals uint64 (each < 2**bits), MSB-first
    if bits == 0 or len(vals) == 0:
        return b""
    shifts = np.arange(bits - 1, -1, -1, dtype=np.uint64)
    bitmat = ((vals[:, None] >> shifts) & _U1).astype(np.uint8)
    return np.packbits(bitmat.reshape(-1)).tobytes()


def _bitunpack(buf, n, bits):  # -> uint64 array length n
    if bits == 0 or n == 0:
        return np.zeros(n, dtype=np.uint64)
    flat = np.unpackbits(np.frombuffer(buf, np.uint8), count=n * bits).astype(np.uint64)
    weights = _U1 << np.arange(bits - 1, -1, -1, dtype=np.uint64)
    return np.sum(flat.reshape(n, bits) * weights, axis=1, dtype=np.uint64)


def enc_for(blk):
    n = len(blk)
    if n == 0:
        return struct.pack("<qB", 0, 0)
    lo = int(blk.min())
    r = blk.view(np.uint64) - np.uint64(lo & 0xFFFFFFFFFFFFFFFF)
    bits = int(r.max()).bit_length()
    return struct.pack("<qB", lo, bits) + _bitpack(r, bits)


def dec_for(raw, dtype, n):
    lo, bits = struct.unpack_from("<qB", raw, 0)
    r = _bitunpack(raw[9:], n, bits)
    return (r + np.uint64(lo & 0xFFFFFFFFFFFFFFFF)).view(np.int64)


def enc_dfor(blk):
    n = len(blk)
    v0 = int(blk[0]) if n else 0
    if n <= 1:
        return struct.pack("<qQB", v0, 0, 0)
    d = (blk[1:].view(np.uint64) - blk[:-1].view(np.uint64)).view(np.int64)
    z = _zigzag(d)
    loz = int(z.min())
    r = z - np.uint64(loz)
    bits = int(r.max()).bit_length()
    return struct.pack("<qQB", v0, loz, bits) + _bitpack(r, bits)


def dec_dfor(raw, dtype, n):
    v0, loz, bits = struct.unpack_from("<qQB", raw, 0)
    if n <= 1:
        return np.array([v0] * n, dtype=np.int64)
    r = _bitunpack(raw[17:], n - 1, bits)
    d = _unzigzag(r + np.uint64(loz))
    out = np.empty(n, dtype=np.int64)
    out[0] = v0
    out[1:] = np.int64(v0) + np.cumsum(d, dtype=np.int64)
    return out


ENCODERS = {
    RAW: enc_raw,
    DELTA: enc_delta,
    DELTA_OF_DELTA: enc_dod,
    XOR: enc_xor,
    RLE: enc_rle,
    FOR: enc_for,
    DELTA_FOR: enc_dfor,
}
DECODERS = {
    RAW: dec_raw,
    DELTA: dec_delta,
    DELTA_OF_DELTA: dec_dod,
    XOR: dec_xor,
    RLE: dec_rle,
    FOR: dec_for,
    DELTA_FOR: dec_dfor,
}

# Candidate codecs per dtype. RAW is always included so the router can never do
# worse than the entropy backend alone.
INT_CANDS = [DELTA_OF_DELTA, DELTA, DELTA_FOR, FOR, RLE, RAW]
FLOAT_CANDS = [XOR, RLE, RAW]
