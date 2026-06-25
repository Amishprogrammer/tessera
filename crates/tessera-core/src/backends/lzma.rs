//! LZMA (XZ) backend, id 2 — the DEFAULT. Pinned to preset `9 | EXTREME` and
//! the FORMAT_XZ defaults (single block, CRC64 check) to match Python's
//! `lzma.compress(b, format=lzma.FORMAT_XZ, preset=9 | lzma.PRESET_EXTREME)`.

use crate::error::{Error, Result};
use std::io::{Read, Write};

// PRESET_EXTREME flag: the high bit, exactly as CPython's `lzma.PRESET_EXTREME`
// (1 << 31). lzma-rust2's encoder checks `preset & 0x8000_0000`.
const PRESET_EXTREME: u32 = 1 << 31;
const PRESET: u32 = 9 | PRESET_EXTREME;

pub(crate) fn compress(data: &[u8]) -> Vec<u8> {
    use lzma_rust2::{XzOptions, XzWriter};
    let opts = XzOptions::with_preset(PRESET);
    // Writing into a Vec is infallible; only an internal logic error could fail.
    let mut w = XzWriter::new(Vec::new(), opts).expect("XzWriter init");
    w.write_all(data).expect("XzWriter write");
    w.finish().expect("XzWriter finish")
}

pub(crate) fn decompress(data: &[u8]) -> Result<Vec<u8>> {
    use lzma_rust2::XzReader;
    let mut r = XzReader::new(data, false);
    let mut out = Vec::new();
    r.read_to_end(&mut out)
        .map_err(|e| Error::BackendDecode(format!("lzma: {e}")))?;
    Ok(out)
}
