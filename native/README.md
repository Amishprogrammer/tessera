# native — Rust core (Phase 2, built)

PyO3/maturin extension `tessera._native` holding the hot per-block kernels.
`codecs.py` / `api.py` use it automatically when present and fall back to the
pure-Python/numpy path otherwise; the on-disk format is identical, so blobs are
portable between the two (verified by `tests/test_native.py`).

## What's here

- `encode_column(data, dtype_code, block_size, exhaustive) -> (table, payloads)`
  — runs the whole per-column block loop in Rust: transform each block with
  every candidate codec (delta / delta-of-delta / XOR / RLE / raw) and keep the
  cheapest by an order-0 entropy estimate (no Python zlib callback).
- `decode_column(table, payloads, n, block_size, dtype_code) -> bytes`
  — inverts the whole column in Rust.

## Build

Needs a Rust toolchain + maturin:

```bash
curl --proto '=https' --tlsv1.2 -sSf https://sh.rustup.rs | sh -s -- -y
pip install maturin
bash native/build.sh        # builds + drops _native.abi3.so into src/tessera/
```

`build.sh` produces an abi3 wheel (one `.so` works across Python ≥ 3.9) and
copies the extension into the package. The `.so` is git-ignored — build per
platform.

## Measured (bench/native_bench.py)

Transform+selection kernels (backend `none`): **encode 1.5–11.4×, decode
2.4–4.3×** vs pure Python. On the `lzma` ratio path the xz pass dominates
wall-clock, so end-to-end is **1.0–1.6×** — the kernels are no longer the
bottleneck, the entropy stage is.

## Next (Phase 2b / 3)

Port the entropy stage (FSE/tANS) into Rust so the ratio path is no longer
gated by Python's lzma; that is also a Phase-3 ratio lever.
