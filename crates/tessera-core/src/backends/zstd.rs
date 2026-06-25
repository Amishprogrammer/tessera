//! zstd backend, id 3. DECODE always available via ruzstd (pure Rust, all
//! targets). ENCODE requires the `native-codecs` feature (C libzstd) and is
//! pinned to level 19 to match Python's `ZstdCompressor(level=19)`. Without the
//! feature, `compress` returns `Error::BackendUnavailable(3)` and the
//! best-of-backend passes skip it — portable blobs still decode everywhere.

use crate::error::{Error, Result};
use std::io::Read;

#[cfg(feature = "native-codecs")]
pub(crate) fn compress(data: &[u8]) -> Result<Vec<u8>> {
    zstd::encode_all(data, 19).map_err(|e| Error::BackendDecode(format!("zstd encode: {e}")))
}

#[cfg(not(feature = "native-codecs"))]
pub(crate) fn compress(_data: &[u8]) -> Result<Vec<u8>> {
    Err(Error::BackendUnavailable(super::ZSTD))
}

pub(crate) fn decompress(data: &[u8]) -> Result<Vec<u8>> {
    let mut d = ruzstd::decoding::StreamingDecoder::new(data)
        .map_err(|e| Error::BackendDecode(format!("zstd: {e}")))?;
    let mut out = Vec::new();
    d.read_to_end(&mut out)
        .map_err(|e| Error::BackendDecode(format!("zstd: {e}")))?;
    Ok(out)
}
