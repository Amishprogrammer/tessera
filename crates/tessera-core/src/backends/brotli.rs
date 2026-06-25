//! brotli backend, id 4. Quality 11 to match Python's
//! `brotli.compress(b, quality=11)`. Window bits 22 is brotli's default
//! (CPython's brotli binding uses lgwin=22 by default).

use crate::error::{Error, Result};
use std::io::Read;

const QUALITY: u32 = 11;
const LGWIN: u32 = 22;
const BUF: usize = 4096;

pub(crate) fn compress(data: &[u8]) -> Vec<u8> {
    let mut out = Vec::new();
    let mut r = brotli::CompressorReader::new(data, BUF, QUALITY, LGWIN);
    r.read_to_end(&mut out).expect("brotli compress");
    out
}

pub(crate) fn decompress(data: &[u8]) -> Result<Vec<u8>> {
    let mut out = Vec::new();
    let mut r = brotli::Decompressor::new(data, BUF);
    r.read_to_end(&mut out)
        .map_err(|e| Error::BackendDecode(format!("brotli: {e}")))?;
    Ok(out)
}
