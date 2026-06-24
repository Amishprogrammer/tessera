# tessera

**Adaptive, per-block, ratio-first time-series compression.**

Most general-purpose compressors (zstd, gzip, xz) leave ratio on the table for
numeric time-series because they ignore structure. The compression-research
literature is consistent on two points:

1. **Cheap domain pre-transforms are the biggest ratio lever** — delta coding
   alone adds *>10 percentage points* to general compressors on time-series
   (UCR/PAMAP2), which is why Gorilla, Chimp, Elf, Sprintz and Pcodec all build
   transforms in.
2. **Achievable ratio is dominated by data character, not the codec** — the
   same data can compress 1.2x or 47x depending on sparsity / cardinality /
   run-length.

tessera acts on both: it splits each column into fixed blocks, picks the best
*transform* per block (so a sparse block, a smooth block, and a regular-cadence
timestamp block each get the right treatment), then hands the residual to a
pluggable entropy backend. The decoder is universal — every block self-describes
its codec.

```
INPUT  time-series columns (int64 timestamps, float64 values)
  │
  ▼  split into 1024-sample blocks
  │
  ▼  ROUTER  picks best codec per block
  ├─ delta-of-delta   (regular timestamps → ~0)
  ├─ XOR              (smooth floats, Gorilla/Chimp family)
  ├─ RLE              (constant / sparse runs)
  └─ raw              (incompressible fallback)
  │
  ▼  ENTROPY backend  (lzma · zlib · zstd)
  ▼
OUTPUT  self-describing blob   +   benchmark vs raw backend
```

## Install

```bash
python -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"        # add ",zstd" for the optional zstandard backend
```

Only hard dependency is **numpy**. The default entropy backend is stdlib
**lzma** (xz) — strong ratio, no external install, and a fair baseline (the Elf
paper reports it "matches Xz").

## Use

```python
import numpy as np
from tessera import encode, decode

ts   = (1_700_000_000 + np.arange(100_000) * 60).astype(np.int64)
vals = 100 + 50 * np.sin(np.arange(100_000) / 100.0)

blob = encode([ts, vals])          # bytes; exhaustive=True picks best codec/block
ts2, vals2 = decode(blob)
assert ts2.tobytes() == ts.tobytes()
```

`encode(cols, backend="lzma", exhaustive=True)` — `exhaustive=False` uses the
cheap statistical probe (faster, near-best).

## Benchmark & test

```bash
python bench/benchmark.py        # ratio vs same backend with no transform
pytest -q                        # bit-exact round-trip across codecs/backends
```

## Status & roadmap

**Phase 1 (done): pure-Python vertical slice.** Working end-to-end encode/decode,
adaptive router, lzma/zlib/zstd backends, round-trip tests, benchmark harness.

**Phase 2: native core.** Port the `codecs.py` kernels to Rust via PyO3/maturin
(`native/`), with Python falling back to pure-Python kernels when the extension
is absent. Targets the hot loop; needs a Rust toolchain.

**Phase 3: ratio upgrades.**
- True **Elf erase** (zero low mantissa bits → more XOR trailing zeros) and
  **Chimp128**-style leading/trailing-zero packing.
- **Pcodec**-style quantile binning for smooth distributions (near-Shannon).
- **FSE / tANS** entropy stage (arithmetic precision at Huffman speed) to replace
  the general-purpose backend on the ratio path.
- Bit-level packing of delta residuals (zigzag varint) instead of int64 arrays.
- Real **Gorilla** baseline + public datasets in the benchmark.

See [`docs/compression-research.md`](docs/compression-research.md) for the cited research basis.

## License

MIT
