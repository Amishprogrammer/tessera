# tessera

**General-purpose compression with a numeric/time-series fast-path.**

tessera compresses *anything* — bytes, text, or numeric columns — and picks a
strategy by content:

- **Arbitrary data** → bakes off the best available engine (xz / brotli / zstd /
  zlib) per input, keeps the smallest, and stores raw if nothing helps (never
  inflates). On a mixed corpus this beats any *single* fixed compressor.
- **Numeric / time-series** → adaptive per-block transforms + a global entropy
  pass, where it *beats* the general compressors outright.

tessera does not reimplement an LZ engine — generic-data ratio is owned by the
engine. Its value is automatic best-engine selection plus domain transforms
where structure exists (the OpenZL philosophy). For numeric data, two research
findings drive the design:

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
  ├─ FOR / delta-FOR  (bit-packed offsets, bounded-range ints)
  ├─ ANS dict / bins  (rANS entropy: low-cardinality or clustered ints)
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

Optional: `bash native/build.sh` compiles the Rust kernels (`tessera._native`)
for faster encode/decode. Without it, tessera runs fully on pure Python.

## Use

```python
from tessera import compress, decompress

# anything: bytes -> bytes
blob = compress(b"arbitrary bytes ...")
assert decompress(blob) == b"arbitrary bytes ..."

# text: str -> str
assert decompress(compress("some text")) == "some text"

# numeric fast-path: int64 / float64 columns
import numpy as np
ts   = (1_700_000_000 + np.arange(100_000) * 60).astype(np.int64)
vals = 100 + 50 * np.sin(np.arange(100_000) / 100.0)
blob = compress([ts, vals])
ts2, vals2 = decompress(blob)
assert ts2.tobytes() == ts.tobytes()
```

`compress(obj, level="max", backend="lzma", exhaustive=True)` — `level` tunes the
general path (`"fast"` for speed); `exhaustive=False` uses the cheap probe on the
numeric path. `encode` / `decode` remain numeric-only aliases.

## Benchmark & test

```bash
python bench/benchmark.py        # numeric: ratio vs same backend, no transform
python bench/compare.py          # numeric: vs gzip/bzip2/xz/zstd/brotli/pcodec
python bench/general.py          # general data: vs the fixed engines (mixed corpus)
pytest -q                        # bit-exact round-trip (133 cases)
```

Measured standing: on numeric/time-series tessera ranks **#2 of 8 at 98% of
pcodec's geomean ratio** (10.70x vs 10.97x) — integers at parity, beating xz,
brotli and zstd-22 by 20–55%. On a mixed general corpus its best-of-engines
selection gives the **highest geomean ratio**, beating any single fixed
compressor, and it never inflates.

## Status & roadmap

**Phase 1 (done): pure-Python slice.** General `compress` / `decompress` for
bytes / str / numeric, adaptive numeric router, best-of-engine general path
(xz / brotli / zstd / zlib + store-raw), round-trip tests (133), benchmark
harnesses (numeric, SOTA comparison, general corpus).

**Phase 2 (done): native core.** Rust kernels (`tessera._native`, PyO3/maturin
in `native/`) run the whole per-block transform + selection loop; Python falls
back to the pure path when the extension is absent, and blobs are portable
between them. Build with `bash native/build.sh`. Kernels are **1.5–11× faster**
(transform/selection layer); end-to-end on the lzma path is **1.0–1.6×** because
the xz pass now dominates — which motivates a native entropy stage next.

**Phase 3 (in progress): ratio upgrades.**
- *Done (3A):* frame-of-reference + bit-packing (`FOR`, `DELTA_FOR`) — the
  offset-coding core of Pcodec/Sprintz. Picked per column against the
  residual+global-entropy strategy by true compressed size, so it never
  regresses. Closes the gap to pcodec on bounded-range integers
  (5.89x → 6.34x ≈ pcodec's 6.40x; beats xz and zstd). Decode is in both the
  Rust and pure paths, so blobs stay portable.
- *Done (3B):* native **rANS** entropy coder + **dictionary** (`ANS_DICT`,
  `ANS_DICT_DELTA`) and **bit-length bin** (`ANS_FRAME`, `ANS_DELTA`) codecs,
  chosen per column against friendly+lzma by true size. Closes the integer gap
  to pcodec — monotonic counter 34.97x → **39.67x** (pcodec 40.31x), bounded
  ints **6.39x** ≈ pcodec 6.40x; geomean 9.85x → **10.25x**. rANS encode is
  native; pure Python provides decode, so blobs stay portable. Block size
  raised to 16K to amortize the per-block model table.
- *Done (3C):* float offset coding via an order-preserving f64↔u64 map (so FOR
  and the ANS codecs apply to floats), a **mode-centered** ANS codec
  (`ANS_CENTER`: dominant value → free), and a 64K block size. Geomean
  10.25x → **10.70x (98% of pcodec)**; sine and bounded ints at 100%, counter
  99%, constant_heavy 97%, random 99%. Optimize loop also tried higher rANS
  precision and a larger dictionary cap — both reverted (no gain).
- *Remaining gap:* sparse floats (90% of pcodec) want run-aware bins; true
  **Elf-erase** / Chimp128 for the XOR path; real **Gorilla** baseline + public
  datasets in the benchmark.

See [`docs/compression-research.md`](docs/compression-research.md) for the cited research basis.

## License

MIT
