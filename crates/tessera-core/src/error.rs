//! Error type for tessera-core.

use thiserror::Error;

/// All failure modes of the tessera container/codecs.
#[derive(Debug, Error)]
pub enum Error {
    #[error("not a tessera blob (bad magic)")]
    BadMagic,
    #[error("unsupported container version {0}")]
    BadVersion(u8),
    #[error("unknown container mode {0}")]
    UnknownMode(u8),
    #[error("unknown codec id {0}")]
    UnknownCodec(u8),
    #[error("unknown backend id {0}")]
    UnknownBackend(u8),
    /// Backend id is valid but not compiled into this build (e.g. zstd ENCODE
    /// without the `native-codecs` feature).
    #[error("backend {0} unavailable in this build")]
    BackendUnavailable(u8),
    #[error("unsupported dtype code {0}; use 0=i64 or 1=f64")]
    BadDtype(u8),
    #[error("all columns must have equal length")]
    UnequalColumns,
    #[error("blob is truncated or malformed")]
    Truncated,
    /// The blob's mode does not match the typed decode API that was called.
    #[error("wrong API for mode {0}")]
    WrongApi(u8),
    #[error("invalid utf-8 in TEXT blob")]
    Utf8,
    #[cfg(feature = "std")]
    #[error("io error: {0}")]
    Io(#[from] std::io::Error),
    /// A backend's own decompressor reported a corrupt/invalid stream.
    #[error("backend decode failed: {0}")]
    BackendDecode(String),
}

pub type Result<T> = core::result::Result<T, Error>;
