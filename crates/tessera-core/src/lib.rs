//! # tessera-core
//!
//! Pure-Rust core of the tessera compressor — the single source of truth shared
//! by the CLI, WASM, Tauri, and mobile frontends. ZERO Python, ZERO PyO3.
//!
//! It is a bit-exact reimplementation of the on-disk TSRA container (version 3):
//! a general best-engine path for arbitrary bytes / text, and an adaptive
//! per-block numeric path (int64 / float64 columns) that beats general
//! compressors. Blobs are byte-compatible with the original Python+native build.
//!
//! ```
//! use tessera_core::{compress_str, decompress_str, Opts};
//! let opts = Opts::default();
//! let blob = compress_str("hello tessera", &opts).unwrap();
//! assert_eq!(decompress_str(&blob).unwrap(), "hello tessera");
//! ```

mod backends;
mod codecs;
mod container;
mod error;
mod numeric;

pub use backends::{Backend, EntropyBackend};
pub use error::{Error, Result};

/// General-path effort. `Max` tries the strongest engines (best ratio, slower);
/// `Fast` sticks to quick ones.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Level {
    Fast,
    Max,
}

/// Stable on-disk entropy backend id: 0=none 1=zlib 2=lzma 3=zstd 4=brotli.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct BackendId(pub u8);

impl BackendId {
    pub const NONE: BackendId = BackendId(0);
    pub const ZLIB: BackendId = BackendId(1);
    pub const LZMA: BackendId = BackendId(2);
    pub const ZSTD: BackendId = BackendId(3);
    pub const BROTLI: BackendId = BackendId(4);
}

/// Compression options. Defaults match the Python `compress(..., level="max",
/// backend="lzma", exhaustive=True)` and `BLOCK_SIZE = 65536`.
#[derive(Debug, Clone, Copy)]
pub struct Opts {
    pub level: Level,
    /// Backend used to measure the numeric friendly-vs-offset A/B (the Python
    /// `backend=` arg; default lzma). The global pass is always best-of-backend.
    pub backend: BackendId,
    pub exhaustive: bool,
    pub block_size: u32,
}

impl Default for Opts {
    fn default() -> Self {
        Opts {
            level: Level::Max,
            backend: BackendId::LZMA,
            exhaustive: true,
            block_size: numeric::BLOCK_SIZE,
        }
    }
}

/// One numeric column: int64 or float64 values.
#[derive(Debug, Clone, PartialEq)]
pub enum Column {
    I64(Vec<i64>),
    F64(Vec<f64>),
}

/// The decoded content of any blob (content-typed by its mode byte).
#[derive(Debug, Clone, PartialEq)]
pub enum Decoded {
    Bytes(Vec<u8>),
    Text(String),
    Numeric(Vec<Column>),
}

/// Parsed container header (from [`inspect`]).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Header {
    pub version: u8,
    /// 0=RAW 1=NUMERIC 2=TEXT.
    pub mode: u8,
    /// Entropy backend id (the global-pass backend for NUMERIC).
    pub backend: u8,
    /// Column count for NUMERIC; `None` for RAW/TEXT.
    pub ncol: Option<u8>,
}

// --------------------------------------------------------------------------- //
// public API
// --------------------------------------------------------------------------- //

/// Compress arbitrary bytes (MODE_RAW). Never inflates: stores raw if no engine
/// beats the input.
pub fn compress(data: &[u8], opts: &Opts) -> Result<Vec<u8>> {
    container::compress_bytes(data, opts)
}

/// Inverse of [`compress`]. Errors if the blob is TEXT or NUMERIC.
pub fn decompress(blob: &[u8]) -> Result<Vec<u8>> {
    container::decompress_bytes(blob)
}

/// Compress a string (MODE_TEXT): utf-8 encoded, then the general path.
pub fn compress_str(s: &str, opts: &Opts) -> Result<Vec<u8>> {
    container::compress_text(s, opts)
}

/// Inverse of [`compress_str`]. Errors if the blob is RAW or NUMERIC.
pub fn decompress_str(blob: &[u8]) -> Result<String> {
    container::decompress_text(blob)
}

/// Decode any tessera blob, returning content typed by its mode byte.
pub fn decompress_any(blob: &[u8]) -> Result<Decoded> {
    container::decompress_any(blob)
}

/// Compress int64/float64 columns (MODE_NUMERIC): adaptive per-block transforms
/// + a best-of-backend global pass. All columns must have equal length.
pub fn compress_numeric(cols: &[Column], opts: &Opts) -> Result<Vec<u8>> {
    container::compress_cols(cols, opts)
}

/// Inverse of [`compress_numeric`].
pub fn decompress_numeric(blob: &[u8]) -> Result<Vec<Column>> {
    container::decompress_numeric(blob)
}

/// Parse the container header without decoding the payload.
pub fn inspect(blob: &[u8]) -> Result<Header> {
    container::inspect(blob)
}

// --------------------------------------------------------------------------- //
// streaming / file helpers (std feature)
// --------------------------------------------------------------------------- //

/// One-shot compression stats.
#[cfg(feature = "std")]
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Stats {
    pub in_len: u64,
    pub out_len: u64,
    pub ratio: f64,
    pub mode: u8,
    pub backend: u8,
}

/// Compress a file as MODE_RAW (the universal path for opaque files).
#[cfg(feature = "std")]
pub fn compress_file(
    src: &std::path::Path,
    dst: &std::path::Path,
    opts: &Opts,
) -> Result<Stats> {
    let data = std::fs::read(src)?;
    let blob = compress(&data, opts)?;
    std::fs::write(dst, &blob)?;
    let h = inspect(&blob)?;
    Ok(Stats {
        in_len: data.len() as u64,
        out_len: blob.len() as u64,
        ratio: if blob.is_empty() { 0.0 } else { data.len() as f64 / blob.len() as f64 },
        mode: h.mode,
        backend: h.backend,
    })
}

/// Decompress a tessera file. RAW/TEXT write the decoded bytes; NUMERIC is not
/// a file-bytes target (use [`decompress_numeric`]).
#[cfg(feature = "std")]
pub fn decompress_file(src: &std::path::Path, dst: &std::path::Path) -> Result<Stats> {
    let blob = std::fs::read(src)?;
    let h = inspect(&blob)?;
    let out = match decompress_any(&blob)? {
        Decoded::Bytes(b) => b,
        Decoded::Text(s) => s.into_bytes(),
        Decoded::Numeric(_) => return Err(Error::WrongApi(container::MODE_NUMERIC)),
    };
    std::fs::write(dst, &out)?;
    Ok(Stats {
        in_len: blob.len() as u64,
        out_len: out.len() as u64,
        ratio: if blob.is_empty() { 0.0 } else { out.len() as f64 / blob.len() as f64 },
        mode: h.mode,
        backend: h.backend,
    })
}
