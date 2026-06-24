"""Top-level container format and the per-block transform router.

Architecture: **adaptive transform per block, single global entropy pass.**
Each column is split into fixed blocks; the router picks the best reversible
*transform* per block (delta / XOR / RLE / raw). All transformed payloads are
concatenated and handed to ONE entropy-backend pass. This is the Parquet-style
"encoding then compression" split — it keeps per-block adaptivity while letting
the entropy coder amortize its header and exploit cross-block redundancy
(compressing each block independently loses badly to a whole-stream compressor).

Blob layout::

    magic   'TSRA'           4 bytes
    version u8
    backend u8               entropy backend id (entropy.BACKEND_IDS)
    ncol    u8
    dtype   u8 * ncol        0 = int64, 1 = float64
    body    ...              entropy-compressed `inner`

    inner (after entropy decompression):
        nsamp u32
        nblk  u32
        table (ncol * nblk) of: codec u8, plen u32     # row-major: col, then block
        payloads: concatenated transformed blocks, same order as table

Block sample counts are derived (BLOCK_SIZE, except the last), so only payload
lengths are stored. The transform router uses a cheap zlib(level=1) size as the
selection oracle, then the real backend compresses once.
"""
import math
import struct
import zlib

import numpy as np

from . import probe
from .codecs import DECODERS, ENCODERS, FLOAT_CANDS, INT_CANDS
from .entropy import BACKEND_IDS, DEFAULT, ID_BACKENDS, squeeze, unsqueeze

MAGIC = b"TSRA"
VERSION = 2
BLOCK_SIZE = 1024


def _dtype_code(arr):
    if arr.dtype == np.int64:
        return 0
    if arr.dtype == np.float64:
        return 1
    raise TypeError(f"unsupported dtype {arr.dtype!r}; use int64 or float64")


def _code_dtype(code):
    return np.int64 if code == 0 else np.float64


def _pick(blk, dtype_code, exhaustive):
    """Choose the transform whose payload is cheapest under a fast proxy.

    Uses zlib level 1 as a stand-in for the (slower) real backend so selection
    stays cheap; the chosen payloads are entropy-coded once, globally.
    """
    if exhaustive:
        cands = INT_CANDS if dtype_code == 0 else FLOAT_CANDS
    else:
        cands = probe.suggest(blk, dtype_code)
    best_id, best_payload, best_cost = None, None, None
    for cid in cands:
        payload = ENCODERS[cid](blk)
        cost = len(zlib.compress(payload, 1))
        if best_cost is None or cost < best_cost:
            best_id, best_payload, best_cost = cid, payload, cost
    return best_id, best_payload


def encode(columns, backend=DEFAULT, exhaustive=True):
    """Compress equal-length int64/float64 columns into a tessera blob.

    exhaustive=True tries every candidate transform per block (best ratio);
    exhaustive=False uses the cheap statistical probe shortlist (faster).
    """
    cols = [np.ascontiguousarray(c) for c in columns]
    if not cols:
        raise ValueError("need at least one column")
    n = len(cols[0])
    if any(len(c) != n for c in cols):
        raise ValueError("all columns must have equal length")
    codes = [_dtype_code(c) for c in cols]
    nblk = math.ceil(n / BLOCK_SIZE) if n else 0

    table = bytearray()
    payloads = bytearray()
    for ci, c in enumerate(cols):
        for b in range(nblk):
            s = b * BLOCK_SIZE
            cid, payload = _pick(c[s : s + BLOCK_SIZE], codes[ci], exhaustive)
            table += struct.pack("<BI", cid, len(payload))
            payloads += payload

    inner = struct.pack("<II", n, nblk) + bytes(table) + bytes(payloads)
    out = bytearray(MAGIC)
    out += bytes([VERSION, BACKEND_IDS[backend], len(cols)])
    out += bytes(codes)
    out += squeeze(inner, backend)
    return bytes(out)


def decode(buf):
    """Inverse of :func:`encode`; returns a list of numpy columns."""
    if buf[:4] != MAGIC:
        raise ValueError("not a tessera blob (bad magic)")
    off = 4
    _version, bid, ncol = buf[off], buf[off + 1], buf[off + 2]
    off += 3
    backend = ID_BACKENDS[bid]
    codes = list(buf[off : off + ncol])
    off += ncol

    inner = unsqueeze(bytes(buf[off:]), backend)
    n, nblk = struct.unpack_from("<II", inner, 0)
    io = 8
    table = []
    for _ in range(ncol * nblk):
        table.append(struct.unpack_from("<BI", inner, io))
        io += 5

    cols = []
    ti = 0
    for ci in range(ncol):
        parts = []
        for b in range(nblk):
            cid, plen = table[ti]
            ti += 1
            s = b * BLOCK_SIZE
            m = min(n, s + BLOCK_SIZE) - s
            parts.append(DECODERS[cid](bytes(inner[io : io + plen]), _code_dtype(codes[ci]), m))
            io += plen
        cols.append(np.concatenate(parts) if parts else np.empty(0, _code_dtype(codes[ci])))
    return cols
