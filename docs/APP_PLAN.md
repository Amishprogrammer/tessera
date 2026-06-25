# tessera → cross-platform app: shipping plan

Synthesized from a multi-agent design workflow (5 design tracks + 3-lens framework
judge panel + adversarial cross-compile feasibility), grounded in the repo.

## Spine

The product **is a Rust codec**. The only real work is amputating PyO3 and porting
~300 lines of Python orchestration (`src/tessera/{api,entropy,probe}.py`) into a
standalone pure-Rust crate `tessera-core`, then wrapping that one crate per platform.

## Architecture

```
                 tessera-core  (Rust, no_std + alloc; std feature for stream/file)
                 ZERO Python. ONE source of truth.
   public API ─▶ lib.rs   compress / decompress / *_numeric / *_str / *_file
                 container.rs  TSRA hdr, VERSION 3, mode dispatch     (was api.py)
                 router.rs     friendly-vs-offset A/B by TRUE size     (api.py+probe.py)
                 numeric.rs    best-of-backend pass, dtype 0=i64/1=f64 (_numeric_body)
                 stream.rs     MODE_STREAM framed chunks               (std only)
                 codecs/   ◀ LIFTED VERBATIM from native/src/lib.rs (ids 0–12)
                 backends/ EntropyBackend trait, stable ids 0–4
   ┌──────────────┬──────────────┬──────────────┬──────────────┬──────────────┐
 tessera-cli   tessera-wasm   tessera-py     tessera-app    tessera-ffi (iOS/Android)
 clap [NOW]    wasm [NOW]     PyO3 shim[NOW] Tauri 2 [NOW]   UniFFI [SDK/Xcode+$]
```

Tauri links `tessera-core` as a normal crate dep; pass the file **path** to Rust,
bytes never cross the JS bridge.

## Backends (stable ids; decode accepts all ids on every target)

| id | name | default (pure-Rust, all targets) | `native-codecs` (desktop only) |
|----|------|----------------------------------|--------------------------------|
| 0 | none | in-crate | in-crate |
| 1 | zlib | flate2/miniz_oxide | flate2/zlib-ng |
| 2 | lzma | **lzma-rust2** (DEFAULT) enc+dec | C liblzma |
| 3 | zstd | **ruzstd DECODE-only** | C zstd enc+dec |
| 4 | brotli | rust-brotli enc+dec | rust-brotli |

**Encoder set is target-aware:** desktop best-of = {none, C-zstd, lzma}; mobile/wasm
best-of = {none, lzma, brotli} (drop zstd encode). Decode of ids 0–4 works everywhere
→ blobs stay portable. On-disk **VERSION stays 3**; only MODE_STREAM would bump to 4.

## Public API (tessera-core)

```rust
pub enum Level { Fast, Max }
pub struct BackendId(pub u8);            // 0=none 1=zlib 2=lzma 3=zstd 4=brotli
pub struct Opts { level: Level, backend: BackendId, exhaustive: bool, block_size: u32 } // dflt Max,LZMA,true,65536
pub enum Error { BadMagic, BadVersion(u8), UnknownMode(u8), UnknownCodec(u8), UnknownBackend(u8),
                 BackendUnavailable(u8), BadDtype(u8), UnequalColumns, Truncated, WrongApi(u8), Io(..) }

pub fn compress(data: &[u8], opts: &Opts) -> Result<Vec<u8>>;     // MODE_RAW
pub fn decompress(blob: &[u8]) -> Result<Vec<u8>>;
pub fn compress_str(s: &str, opts: &Opts) -> Result<Vec<u8>>;     // MODE_TEXT
pub fn decompress_str(blob: &[u8]) -> Result<String>;
pub enum Decoded { Bytes(Vec<u8>), Text(String), Numeric(Vec<Column>) }
pub fn decompress_any(blob: &[u8]) -> Result<Decoded>;

pub enum Column { I64(Vec<i64>), F64(Vec<f64>) }
pub fn compress_numeric(cols: &[Column], opts: &Opts) -> Result<Vec<u8>>; // MODE_NUMERIC
pub fn decompress_numeric(blob: &[u8]) -> Result<Vec<Column>>;

// streaming/file (std feature)
pub struct Stats { in_len: u64, out_len: u64, ratio: f64, mode: u8, backend: u8 }
pub fn compress_file(src: &Path, dst: &Path, opts: &Opts) -> Result<Stats>;
pub fn decompress_file(src: &Path, dst: &Path) -> Result<Stats>;
pub fn inspect(blob: &[u8]) -> Result<Header>;

pub trait EntropyBackend { fn id(&self)->u8; fn compress(&self,&[u8])->Result<Vec<u8>>; fn decompress(&self,&[u8])->Result<Vec<u8>>; }
```

## Monorepo layout

```
tessera/                      # repo root becomes a Cargo workspace
├── Cargo.toml                # [workspace]
├── src/tessera/              # current Python pkg — kept until tessera-py replaces _native
├── crates/
│   ├── tessera-core/         # pure Rust; features: std, pure-backends(default), native-codecs
│   │   └── src/{lib,error,container,router,numeric,stream}.rs
│   │       backends/{mod,none,zlib,lzma,zstd,brotli}.rs
│   │       codecs/{mod,transform,forref,rans,ans,qbin,bits}.rs   ◀ lifted from native/src/lib.rs
│   │   └── tests/{roundtrip.rs, vectors.rs}   # golden .tsr corpus, bit-exact
│   ├── tessera-cli/          # clap v4 bin "tessera"          [Phase 1]
│   ├── tessera-wasm/         # wasm-bindgen                   [Phase 2]
│   ├── tessera-py/           # maturin/PyO3 shim; keeps 133 pytest green
│   └── tessera-ffi/          # UniFFI; iOS XCFramework + Android cargo-ndk [Phase 4/6]
├── apps/tessera-app/         # Tauri 2 (src-tauri deps tessera-core + web UI) [Phase 3]
├── tests/fixtures/*.tsr      # golden blobs shared by all frontends
└── native/                   # OLD crate — deleted after tessera-py + golden vectors pass
```

## Phases (value × verifiability)

| Phase | Deliverable | Gated? |
|---|---|---|
| 0 | Extract `tessera-core` (pure Rust); freeze golden blobs; keep pytest green via `tessera-py` | **NO — now** |
| 1 | `tessera-cli` (c/d/inspect, stdin/stdout, verify-on-write) | **NO — now** |
| 2 | `tessera-wasm` + drag-drop demo page | **NO — now** |
| 3 | Tauri 2 desktop (Mac local; Win/Linux via free CI) | **NO — now** |
| 4 | Android sideload APK (UniFFI + cargo-ndk) | Android SDK+NDK (free) |
| 5 | Sign all (Apple $99 + Google $25 + optional Win cert) | Paid accounts |
| 6 | iOS (XCFramework) → App Store | Xcode + Apple $99 |

Min spend to ship all five signed: **~$124**.

## Buildable NOW vs blocked

- **GREEN now (Rust 1.96 + maturin, aarch64-apple-darwin):** tessera-core, CLI (mac;
  `rustup target add x86_64-apple-darwin` for universal), WASM (`+wasm32-unknown-unknown`),
  tessera-py shim (`bash native/build.sh`), Tauri desktop unsigned (Mac).
- **YELLOW (free CI / installs):** Linux + Windows binaries via free CI runners; Android
  sideload APK after installing SDK+NDK (no account).
- **RED (blocked here):** iOS (no Xcode) and any signed/store build (paid accounts).

## Critical correctness gates (from adversarial verify)

1. **Golden-blob corpus:** emit `tests/fixtures/*.tsr` from the *current* Python build
   (bytes, text, README numeric example, the 6 `bench/compare.py` datasets). `tessera-core`
   must decode each **bit-exact**. Pins the on-disk format before any refactor.
2. **lzma conformance:** encode with lzma-rust2, decode with C liblzma → bit-exact (lzma
   is the default backend; lzma-rust2 has no public at-scale XZ-conformance proof).
3. **Fuzz:** `cargo-fuzz` on `decompress_any` (untrusted-file path); pin ruzstd ≥ 0.7.3
   (RUSTSEC-2024-0400); checked reads → `Error::Truncated`.
4. **Pin levels** to match Python (lzma 9|EXTREME, zstd 19, brotli 11) so ratios stay comparable.

## Next 3 steps

1. Stand up the Cargo workspace; lift `native/src/lib.rs` codecs into `tessera-core/src/codecs/*`
   (drop the PyO3 blocks + `use pyo3`); add deps lzma-rust2, brotli, flate2, ruzstd, thiserror;
   `cargo build -p tessera-core`.
2. Freeze golden blobs (Python script on current pkg); port `container/router/numeric/backends`
   from `api.py`/`entropy.py`; `tests/vectors.rs` asserts bit-exact decode; lzma↔C conformance test.
3. Re-light 133 pytest via `tessera-py` shim; scaffold `tessera-cli`; assert `c→d→cmp` + CLI-blob-opens-in-Python.
