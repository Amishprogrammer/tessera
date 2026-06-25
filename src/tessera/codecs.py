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
# ANS codecs (encoded only by the native core; pure path provides decode only)
ANS_FRAME, ANS_DELTA, ANS_DICT, ANS_DICT_DELTA, ANS_CENTER = 7, 8, 9, 10, 11
QBIN = 12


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


_MSB = np.uint64(1 << 63)


def _sortable_to_float(s):  # order-preserving u64 -> f64 bit pattern (u64)
    return np.where((s >> np.uint64(63)) != 0, s & ~_MSB, ~s)


def _finish(u, dtype):
    """Map decoded u64 values to the column dtype. Offset codecs store ints
    directly and floats as their order-preserving image, so floats invert."""
    u = np.ascontiguousarray(u, dtype=np.uint64)
    if dtype == np.float64:
        return _sortable_to_float(u).view(np.float64)
    return u.view(np.int64)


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
    return _finish(r + np.uint64(lo & 0xFFFFFFFFFFFFFFFF), dtype)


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
        return _finish(np.array([v0] * n, dtype=np.int64).view(np.uint64), dtype)
    r = _bitunpack(raw[17:], n - 1, bits)
    d = _unzigzag(r + np.uint64(loz))
    out = np.empty(n, dtype=np.int64)
    out[0] = v0
    out[1:] = np.int64(v0) + np.cumsum(d, dtype=np.int64)
    return _finish(out.view(np.uint64), dtype)


# --------------------------------------------------------------------------- #
# ANS decode (pure-Python fallback; mirrors the native rANS exactly so native-
# encoded blobs stay decodable without the extension). Encode is native-only.
# --------------------------------------------------------------------------- #
_PROB_BITS = 12
_PROB_M = 1 << 12
_RANS_L = 1 << 23


def _rans_decode(buf, n, freqs):
    cum = [0]
    for f in freqs:
        cum.append(cum[-1] + f)
    slot = bytearray(_PROB_M)
    for s in range(len(freqs)):
        for sl in range(cum[s], cum[s + 1]):
            slot[sl] = s
    out = [0] * n
    pos = len(buf) - 4
    x = int.from_bytes(bytes(buf[pos : pos + 4]), "little")
    for i in range(n):
        sl = x & (_PROB_M - 1)
        s = slot[sl]
        out[i] = s
        x = freqs[s] * (x >> _PROB_BITS) + sl - cum[s]
        while x < _RANS_L:
            pos -= 1
            x = (x << 8) | buf[pos]
    return out


class _BitReader:
    def __init__(self, buf):
        self.b, self.p = buf, 0

    def read(self, bits):
        v = 0
        for _ in range(bits):
            v = (v << 1) | ((self.b[self.p >> 3] >> (7 - (self.p & 7))) & 1)
            self.p += 1
        return v


def _read_freqs(raw, o, nsym):
    return [struct.unpack_from("<H", raw, o + 2 * k)[0] for k in range(nsym)], o + 2 * nsym


def _ans_residuals(raw, o, n):
    nbins = raw[o]
    o += 1
    freqs, o = _read_freqs(raw, o, nbins)
    rans_len = struct.unpack_from("<I", raw, o)[0]
    o += 4
    bins = _rans_decode(raw[o : o + rans_len], n, freqs)
    o += rans_len
    br = _BitReader(raw[o:])
    res = np.empty(n, dtype=np.uint64)
    for i in range(n):
        bl = bins[i]
        res[i] = np.uint64(0 if bl == 0 else (1 << (bl - 1)) | br.read(bl - 1))
    return res


def _dict_residuals(raw, o, n):
    nd = struct.unpack_from("<H", raw, o)[0]
    o += 2
    dvals = np.frombuffer(raw, np.uint64, nd, o).copy()
    o += 8 * nd
    freqs, o = _read_freqs(raw, o, nd)
    idx = _rans_decode(raw[o:], n, freqs)
    return dvals[np.asarray(idx, dtype=np.intp)]


def _from_deltas(v0, z, n):
    out = np.empty(n, dtype=np.int64)
    out[0] = v0
    out[1:] = np.int64(v0) + np.cumsum(_unzigzag(z), dtype=np.int64)
    return out


def dec_ans_frame(raw, dtype, n):
    base = struct.unpack_from("<q", raw, 0)[0]
    res = _ans_residuals(raw, 8, n)
    return _finish(res + np.uint64(base & 0xFFFFFFFFFFFFFFFF), dtype)


def dec_ans_delta(raw, dtype, n):
    v0 = struct.unpack_from("<q", raw, 0)[0]
    if n <= 1:
        return _finish(np.array([v0] * n, dtype=np.int64).view(np.uint64), dtype)
    base = struct.unpack_from("<Q", raw, 8)[0]
    z = _ans_residuals(raw, 16, n - 1) + np.uint64(base)
    return _finish(_from_deltas(v0, z, n).view(np.uint64), dtype)


def dec_ans_dict(raw, dtype, n):
    return _finish(_dict_residuals(raw, 0, n), dtype)


def dec_ans_dict_delta(raw, dtype, n):
    v0 = struct.unpack_from("<q", raw, 0)[0]
    if n <= 1:
        return _finish(np.array([v0] * n, dtype=np.int64).view(np.uint64), dtype)
    return _finish(_from_deltas(v0, _dict_residuals(raw, 8, n - 1), n).view(np.uint64), dtype)


def dec_ans_center(raw, dtype, n):
    modei = struct.unpack_from("<q", raw, 0)[0]
    res = _ans_residuals(raw, 8, n)
    vals = np.uint64(modei & 0xFFFFFFFFFFFFFFFF) + _unzigzag(res).view(np.uint64)
    return _finish(vals, dtype)


def dec_qbin(raw, dtype, n):
    nbins = struct.unpack_from("<H", raw, 0)[0]
    o = 2
    blo = np.empty(nbins, np.uint64)
    obv = [0] * nbins
    freqs = [0] * nbins
    for b in range(nbins):
        blo[b] = struct.unpack_from("<Q", raw, o)[0]
        obv[b] = raw[o + 8]
        freqs[b] = struct.unpack_from("<H", raw, o + 9)[0]
        o += 11
    rans_len = struct.unpack_from("<I", raw, o)[0]
    o += 4
    binid = _rans_decode(raw[o : o + rans_len], n, freqs)
    o += rans_len
    br = _BitReader(raw[o:])
    sval = np.empty(n, np.uint64)
    for i in range(n):
        b = binid[i]
        sval[i] = blo[b] + np.uint64(br.read(obv[b]) if obv[b] else 0)
    if dtype == np.float64:  # QBIN self-handles the order-preserving inverse
        return _sortable_to_float(sval).view(np.float64)
    return (sval ^ _MSB).view(np.int64)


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
    ANS_FRAME: dec_ans_frame,
    ANS_DELTA: dec_ans_delta,
    ANS_DICT: dec_ans_dict,
    ANS_DICT_DELTA: dec_ans_dict_delta,
    ANS_CENTER: dec_ans_center,
    QBIN: dec_qbin,
}

# Candidate codecs per dtype. RAW is always included so the router can never do
# worse than the entropy backend alone.
INT_CANDS = [DELTA_OF_DELTA, DELTA, DELTA_FOR, FOR, RLE, RAW]
FLOAT_CANDS = [XOR, RLE, RAW]
