"""General-purpose container with a numeric fast-path.

tessera compresses *any* input, picking a strategy by content:

* **RAW**  (arbitrary ``bytes``) — bake-off across the available general engines
  (xz / brotli / zstd / zlib), keep the smallest; store uncompressed if nothing
  helps, so tessera never inflates.
* **TEXT** (``str``) — utf-8 encoded, then RAW; decompresses back to ``str``.
* **NUMERIC** (int64 / float64 ``ndarray`` columns) — adaptive transform per
  1024-sample block (delta / delta-of-delta / XOR / RLE / raw) + a single global
  entropy pass. This is where tessera *beats* general compressors.

Blob layout::

    magic 'TSRA'  4 | version u8 | mode u8 | <mode body>

    mode RAW(0)/TEXT(2):  backend u8 | payload
    mode NUMERIC(1):      backend u8 | ncol u8 | dtype u8*ncol | entropy(inner)
        inner: nsamp u32 | nblk u32 | table(codec u8, plen u32)*ncol*nblk | payloads

The decoder is universal: mode + per-block codec ids make every blob
self-describing. Use :func:`compress` / :func:`decompress` for anything;
:func:`encode` / :func:`decode` remain numeric-only aliases.
"""
import math
import struct

import numpy as np

from .codecs import (
    DECODERS,
    DELTA,
    DELTA_FOR,
    DELTA_OF_DELTA,
    ENCODERS,
    FOR,
    RAW,
    RLE,
    XOR,
)
from .entropy import BACKEND_IDS, DEFAULT, ID_BACKENDS, raw_candidates, squeeze, unsqueeze

MAGIC = b"TSRA"
VERSION = 3
# Larger blocks amortize the per-block model overhead of the ANS codecs (the
# dictionary/freq table is re-sent per block). 64K (pcodec's page size) is the
# knee of the ratio curve; beyond it gains are marginal and random-access
# granularity suffers. Stored in the blob, so it can change.
BLOCK_SIZE = 65536

MODE_RAW, MODE_NUMERIC, MODE_TEXT = 0, 1, 2

try:
    from . import _native
except Exception:  # pragma: no cover - native extension is optional
    _native = None

# Use the native kernels when built; toggle off for benchmarking the pure path.
USE_NATIVE = _native is not None

# Backends tried for the numeric global pass (best-of). "none" wins on already-
# compact ANS/QBIN payloads; zstd/lzma on friendly residuals. brotli-11 is
# omitted — slow and never wins on numeric residuals here.
_NUM_BACKENDS = ["none"] + [b for b in ("zstd", "lzma") if b in raw_candidates("max")]


# --------------------------------------------------------------------------- #
# general (RAW / TEXT) path
# --------------------------------------------------------------------------- #
def _raw_pick(data, level):
    """Smallest of the candidate engines, or store-raw if none helps."""
    best_name, best = "none", bytes(data)
    for name in raw_candidates(level):
        c = squeeze(data, name)
        if len(c) < len(best):
            best_name, best = name, c
    return BACKEND_IDS[best_name], best


# --------------------------------------------------------------------------- #
# numeric path
# --------------------------------------------------------------------------- #
def _dtype_code(arr):
    if arr.dtype == np.int64:
        return 0
    if arr.dtype == np.float64:
        return 1
    raise TypeError(f"unsupported dtype {arr.dtype!r}; use int64 or float64")


def _code_dtype(code):
    return np.int64 if code == 0 else np.float64


def _as_cols(obj):
    if isinstance(obj, np.ndarray):
        return [np.ascontiguousarray(obj)]
    if isinstance(obj, (list, tuple)) and obj and all(isinstance(c, np.ndarray) for c in obj):
        return [np.ascontiguousarray(c) for c in obj]
    raise TypeError(
        "compress() accepts bytes, str, an int64/float64 ndarray, or a list of them"
    )


def _order0_bits(buf):
    """Order-0 (byte-histogram) entropy in bits — the cheap per-block oracle
    used to pick a codec within one strategy."""
    if not buf:
        return 0.0
    h = np.bincount(np.frombuffer(buf, np.uint8), minlength=256).astype(np.float64)
    n = h.sum()
    p = h[h > 0] / n
    return float(-(p * np.log2(p)).sum() * n)


# Two per-block strategies that must not be mixed under one global entropy pass:
# FRIENDLY codecs leave residuals for the global pass to compress; OFFSET codecs
# (the FOR family) self-pack and largely bypass it. We choose between them per
# column by true (squeezed) size instead.
_FRIENDLY = {0: [DELTA_OF_DELTA, DELTA, RLE, RAW], 1: [XOR, RLE, RAW]}
_OFFSET = {0: [DELTA_FOR, FOR, RAW]}


def _encode_col(c, code, cands):
    """Per-block: pick the cheapest codec in `cands` by order-0 entropy."""
    n = len(c)
    nblk = math.ceil(n / BLOCK_SIZE) if n else 0
    tb, pb = bytearray(), bytearray()
    for b in range(nblk):
        blk = c[b * BLOCK_SIZE : b * BLOCK_SIZE + BLOCK_SIZE]
        best_id, best_pl, best = None, None, None
        for cid in cands:
            pl = ENCODERS[cid](blk)
            k = _order0_bits(pl)
            if best is None or k < best:
                best, best_id, best_pl = k, cid, pl
        tb += struct.pack("<BI", best_id, len(best_pl))
        pb += best_pl
    return bytes(tb), bytes(pb)


def _numeric_body(cols, backend, exhaustive):
    n = len(cols[0])
    if any(len(c) != n for c in cols):
        raise ValueError("all columns must have equal length")
    codes = [_dtype_code(c) for c in cols]
    nblk = math.ceil(n / BLOCK_SIZE) if n else 0

    tparts, pparts = [], []
    for ci, c in enumerate(cols):
        code = codes[ci]
        # friendly strategy: native kernels if built, else pure
        if USE_NATIVE and _native is not None:
            t, p = _native.encode_column(c.tobytes(), code, BLOCK_SIZE, exhaustive)
        else:
            t, p = _encode_col(c, code, _FRIENDLY[code])
        # offset strategy: self-packed codecs (FOR + ANS family) that bypass the
        # global pass; native handles ints and (sortable-mapped) floats, pure
        # path handles ints only. Keep it if it squeezes smaller for this column.
        offset = None
        if exhaustive:
            if USE_NATIVE and _native is not None:
                offset = _native.encode_offset_column(c.tobytes(), code, BLOCK_SIZE)
            elif code == 0:
                offset = _encode_col(c, code, _OFFSET[code])
        if offset is not None:
            to, po = offset
            if len(squeeze(po, backend)) < len(squeeze(p, backend)):
                t, p = to, po
        tparts.append(t)
        pparts.append(p)
    table, payloads = b"".join(tparts), b"".join(pparts)

    inner = struct.pack("<III", n, nblk, BLOCK_SIZE) + table + payloads
    # best-of-backend for the global pass: ANS/QBIN payloads are already compact
    # so "none" (store) often wins by avoiding framing overhead, while friendly
    # residuals still want lzma/zstd. Pick the smallest; the id is stored.
    best_bid, best_body = None, None
    for bname in _NUM_BACKENDS:
        comp = squeeze(inner, bname)
        if best_body is None or len(comp) < len(best_body):
            best_bid, best_body = BACKEND_IDS[bname], comp
    return bytes([best_bid, len(cols)]) + bytes(codes) + best_body


def _numeric_decode(body):
    bid, ncol = body[0], body[1]
    off = 2
    backend = ID_BACKENDS[bid]
    codes = list(body[off : off + ncol])
    off += ncol
    inner = unsqueeze(bytes(body[off:]), backend)

    n, nblk, bsize = struct.unpack_from("<III", inner, 0)
    tbl_sz = ncol * nblk * 5
    table_all = inner[12 : 12 + tbl_sz]
    payloads_all = inner[12 + tbl_sz :]

    if USE_NATIVE and _native is not None:
        cols, po = [], 0
        for ci in range(ncol):
            tcol = table_all[ci * nblk * 5 : (ci + 1) * nblk * 5]
            plen_sum = sum(struct.unpack_from("<I", tcol, k * 5 + 1)[0] for k in range(nblk))
            pcol = payloads_all[po : po + plen_sum]
            po += plen_sum
            out = _native.decode_column(bytes(tcol), bytes(pcol), n, bsize, codes[ci])
            cols.append(np.frombuffer(out, dtype=_code_dtype(codes[ci])))
        return cols

    cols, ti, io = [], 0, 0
    for ci in range(ncol):
        parts = []
        for b in range(nblk):
            cid, plen = struct.unpack_from("<BI", table_all, ti)
            ti += 5
            s = b * bsize
            m = min(n, s + bsize) - s
            parts.append(
                DECODERS[cid](bytes(payloads_all[io : io + plen]), _code_dtype(codes[ci]), m)
            )
            io += plen
        cols.append(np.concatenate(parts) if parts else np.empty(0, _code_dtype(codes[ci])))
    return cols


# --------------------------------------------------------------------------- #
# public API
# --------------------------------------------------------------------------- #
def compress(obj, *, level="max", backend=DEFAULT, exhaustive=True):
    """Compress bytes, str, or int64/float64 ndarray column(s).

    level — general-path effort ("max" best ratio, "fast" quicker).
    backend / exhaustive — numeric-path entropy backend and codec search.
    """
    out = bytearray(MAGIC)
    out += bytes([VERSION])
    if isinstance(obj, (bytes, bytearray, memoryview)):
        bid, body = _raw_pick(bytes(obj), level)
        out += bytes([MODE_RAW, bid]) + body
    elif isinstance(obj, str):
        bid, body = _raw_pick(obj.encode("utf-8"), level)
        out += bytes([MODE_TEXT, bid]) + body
    else:
        out += bytes([MODE_NUMERIC]) + _numeric_body(_as_cols(obj), backend, exhaustive)
    return bytes(out)


def decompress(blob):
    """Inverse of :func:`compress`; returns bytes, str, or list of ndarrays."""
    if blob[:4] != MAGIC:
        raise ValueError("not a tessera blob (bad magic)")
    mode = blob[5]
    if mode in (MODE_RAW, MODE_TEXT):
        bid = blob[6]
        payload = bytes(blob[7:])
        data = payload if bid == 0 else unsqueeze(payload, ID_BACKENDS[bid])
        return data.decode("utf-8") if mode == MODE_TEXT else data
    if mode == MODE_NUMERIC:
        return _numeric_decode(blob[6:])
    raise ValueError(f"unknown mode {mode}")


# Back-compat numeric-only aliases.
def encode(columns, backend=DEFAULT, exhaustive=True):
    return compress(columns, backend=backend, exhaustive=exhaustive)


def decode(blob):
    return decompress(blob)
