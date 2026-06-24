"""Cheap per-block statistics used by the fast (non-exhaustive) router.

The exhaustive router just encodes every candidate and keeps the smallest, which
is optimal but costs N encodes per block. The probe estimates the likely winner
from O(n) stats so the fast path can try only a short, ordered shortlist.
"""
import numpy as np

from .codecs import DELTA, DELTA_OF_DELTA, RAW, RLE, XOR


def same_frac(blk):
    """Fraction of elements bit-equal to their predecessor (RLE signal)."""
    u = np.ascontiguousarray(blk).view(np.uint64)
    if len(u) < 2:
        return 0.0
    return float(np.count_nonzero(u[1:] == u[:-1])) / (len(u) - 1)


def suggest(blk, dtype_code):
    """Ordered candidate shortlist (always ends in RAW)."""
    rle_first = same_frac(blk) > 0.5
    if dtype_code == 0:  # int64
        order = [DELTA_OF_DELTA, DELTA, RAW]
    else:  # float64
        order = [XOR, RAW]
    return [RLE] + order if rle_first else order
