//! zlib backend, id 1. Level 9 to match Python's `zlib.compress(b, 9)`.

use crate::error::{Error, Result};
use flate2::{read::ZlibDecoder, write::ZlibEncoder, Compression};
use std::io::{Read, Write};

pub(crate) fn compress(data: &[u8]) -> Vec<u8> {
    let mut e = ZlibEncoder::new(Vec::new(), Compression::new(9));
    e.write_all(data).expect("zlib write");
    e.finish().expect("zlib finish")
}

pub(crate) fn decompress(data: &[u8]) -> Result<Vec<u8>> {
    let mut d = ZlibDecoder::new(data);
    let mut out = Vec::new();
    d.read_to_end(&mut out)
        .map_err(|e| Error::BackendDecode(format!("zlib: {e}")))?;
    Ok(out)
}
