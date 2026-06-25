//! Entropy backends: the byte-level compressors tessera can use, either as the
//! final stage of the numeric pipeline or as the engine for the general (RAW)
//! path. Stable on-disk ids (never renumber — blobs depend on these):
//!
//!   0 none · 1 zlib · 2 lzma · 3 zstd · 4 brotli
//!
//! Decode of all ids 0–4 works on every target. Encode of id 3 (zstd) requires
//! the `native-codecs` feature; without it, `squeeze` returns
//! `Error::BackendUnavailable(3)` (the numeric/raw paths simply never select it,
//! so portable blobs still decode everywhere).

mod brotli;
mod lzma;
mod zlib;
mod zstd;

use crate::error::{Error, Result};

pub(crate) const NONE: u8 = 0;
pub(crate) const ZLIB: u8 = 1;
pub(crate) const LZMA: u8 = 2;
pub(crate) const ZSTD: u8 = 3;
pub(crate) const BROTLI: u8 = 4;

/// Compress `data` with backend `id`. `none` returns the bytes unchanged.
pub(crate) fn squeeze(data: &[u8], id: u8) -> Result<Vec<u8>> {
    match id {
        NONE => Ok(data.to_vec()),
        ZLIB => Ok(zlib::compress(data)),
        LZMA => Ok(lzma::compress(data)),
        ZSTD => zstd::compress(data),
        BROTLI => Ok(brotli::compress(data)),
        other => Err(Error::UnknownBackend(other)),
    }
}

/// Decompress `data` with backend `id`. Decode of every id works on all targets.
pub(crate) fn unsqueeze(data: &[u8], id: u8) -> Result<Vec<u8>> {
    match id {
        NONE => Ok(data.to_vec()),
        ZLIB => zlib::decompress(data),
        LZMA => lzma::decompress(data),
        ZSTD => zstd::decompress(data),
        BROTLI => brotli::decompress(data),
        other => Err(Error::UnknownBackend(other)),
    }
}

/// Whether backend `id` can ENCODE in this build (decode is always available
/// for 0–4). Used by the numeric/raw best-of passes to skip unavailable ids.
pub(crate) fn can_encode(id: u8) -> bool {
    match id {
        NONE | ZLIB | LZMA | BROTLI => true,
        ZSTD => cfg!(feature = "native-codecs"),
        _ => false,
    }
}

/// Object-safe trait mirroring the Python backend interface, exposed for users
/// who want to plug the backends directly (matches APP_PLAN `EntropyBackend`).
pub trait EntropyBackend {
    fn id(&self) -> u8;
    fn compress(&self, data: &[u8]) -> Result<Vec<u8>>;
    fn decompress(&self, data: &[u8]) -> Result<Vec<u8>>;
}

/// A backend selected by id; `compress`/`decompress` dispatch through the same
/// tables the container uses.
pub struct Backend(pub u8);
impl EntropyBackend for Backend {
    fn id(&self) -> u8 {
        self.0
    }
    fn compress(&self, data: &[u8]) -> Result<Vec<u8>> {
        squeeze(data, self.0)
    }
    fn decompress(&self, data: &[u8]) -> Result<Vec<u8>> {
        unsqueeze(data, self.0)
    }
}
