# native — Phase 2 Rust core (planned)

The hot path is the per-block transform kernels in `src/tessera/codecs.py`
(delta-of-delta, XOR, RLE) and, later, the FSE/tANS entropy stage. This
directory will hold a Rust crate exposing those kernels to Python via
[PyO3](https://pyo3.rs) + [maturin](https://www.maturin.rs).

## Design

- `tessera._native` (compiled extension) mirrors the `codecs.py` function
  signatures: `enc_xor(blk) -> bytes`, `dec_xor(raw, n) -> ndarray`, etc.
- `codecs.py` imports `_native` and uses it when present, else falls back to the
  pure-Python/numpy implementations. The on-disk format is identical, so blobs
  are portable between the two.
- Operate on borrowed numpy buffers (zero-copy) via `numpy` + `rust-numpy`.

## Why Rust

Field standard for new codecs (Pcodec, parts of the zstd toolchain). Memory-safe
with C-competitive performance and clean Python bindings.

## Bootstrap (when a toolchain is available)

```bash
# this environment currently has no cargo/rustup — install first:
curl --proto '=https' --tlsv1.2 -sSf https://sh.rustup.rs | sh
pip install maturin
maturin init --bindings pyo3        # run inside native/
maturin develop --release           # builds + installs tessera._native
```

Until then, tessera runs fully on the pure-Python kernels.
