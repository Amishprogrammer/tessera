//! TSRA container: header, version, mode dispatch, and the general (RAW/TEXT)
//! best-engine pick. Ported from `compress` / `decompress` / `_raw_pick` in
//! `src/tessera/api.py`.
//!
//! Blob layout:
//!   magic 'TSRA' (4) | version u8 | mode u8 | <mode body>
//!     RAW(0)/TEXT(2):  backend u8 | payload
//!     NUMERIC(1):      backend u8 | ncol u8 | dtype u8*ncol | entropy(inner)

use crate::backends::{self, BROTLI, LZMA, NONE, ZLIB, ZSTD};
use crate::error::{Error, Result};
use crate::numeric::{numeric_body, numeric_decode};
use crate::{Column, Decoded, Header, Level, Opts};

pub(crate) const MAGIC: &[u8; 4] = b"TSRA";
pub(crate) const VERSION: u8 = 3;

pub(crate) const MODE_RAW: u8 = 0;
pub(crate) const MODE_NUMERIC: u8 = 1;
pub(crate) const MODE_TEXT: u8 = 2;

// raw_candidates order, by backend id. max = lzma,brotli,zstd,zlib; fast =
// zstd,zlib. (`none` is the implicit floor, handled separately.) Ids whose
// ENCODE is unavailable in this build are skipped.
const RAW_MAX: [u8; 4] = [LZMA, BROTLI, ZSTD, ZLIB];
const RAW_FAST: [u8; 2] = [ZSTD, ZLIB];

/// Smallest of the candidate engines, or store-raw (`none`) if none helps —
/// strict-less replacement, so ties keep the earlier candidate (and `none`).
fn raw_pick(data: &[u8], level: Level) -> Result<(u8, Vec<u8>)> {
    let order: &[u8] = match level {
        Level::Max => &RAW_MAX,
        Level::Fast => &RAW_FAST,
    };
    let mut best_id = NONE;
    let mut best = data.to_vec();
    for &id in order {
        if !backends::can_encode(id) {
            continue;
        }
        let c = backends::squeeze(data, id)?;
        if c.len() < best.len() {
            best_id = id;
            best = c;
        }
    }
    Ok((best_id, best))
}

fn header(mode: u8, backend: u8) -> Vec<u8> {
    let mut out = Vec::with_capacity(6);
    out.extend_from_slice(MAGIC);
    out.push(VERSION);
    out.push(mode);
    if mode != MODE_NUMERIC {
        out.push(backend);
    }
    out
}

pub(crate) fn compress_bytes(data: &[u8], opts: &Opts) -> Result<Vec<u8>> {
    let (bid, body) = raw_pick(data, opts.level)?;
    let mut out = header(MODE_RAW, bid);
    out.extend_from_slice(&body);
    Ok(out)
}

pub(crate) fn compress_text(s: &str, opts: &Opts) -> Result<Vec<u8>> {
    let (bid, body) = raw_pick(s.as_bytes(), opts.level)?;
    let mut out = header(MODE_TEXT, bid);
    out.extend_from_slice(&body);
    Ok(out)
}

pub(crate) fn compress_cols(cols: &[Column], opts: &Opts) -> Result<Vec<u8>> {
    let body = numeric_body(cols, opts.backend.0, opts.exhaustive)?;
    let mut out = header(MODE_NUMERIC, 0);
    out.extend_from_slice(&body);
    Ok(out)
}

fn parse_head(blob: &[u8]) -> Result<u8> {
    if blob.len() < 6 {
        return Err(Error::Truncated);
    }
    if &blob[0..4] != MAGIC {
        return Err(Error::BadMagic);
    }
    let version = blob[4];
    if version != VERSION {
        return Err(Error::BadVersion(version));
    }
    Ok(blob[5])
}

/// Decode the general (RAW/TEXT) payload: backend byte then payload.
fn decode_general(blob: &[u8]) -> Result<Vec<u8>> {
    // header is 6 bytes; byte 6 is the backend id, 7.. is the payload.
    if blob.len() < 7 {
        return Err(Error::Truncated);
    }
    let bid = blob[6];
    let payload = &blob[7..];
    backends::unsqueeze(payload, bid)
}

pub(crate) fn decompress_any(blob: &[u8]) -> Result<Decoded> {
    let mode = parse_head(blob)?;
    match mode {
        MODE_RAW => Ok(Decoded::Bytes(decode_general(blob)?)),
        MODE_TEXT => {
            let bytes = decode_general(blob)?;
            let s = String::from_utf8(bytes).map_err(|_| Error::Utf8)?;
            Ok(Decoded::Text(s))
        }
        MODE_NUMERIC => Ok(Decoded::Numeric(numeric_decode(&blob[6..])?)),
        other => Err(Error::UnknownMode(other)),
    }
}

pub(crate) fn decompress_bytes(blob: &[u8]) -> Result<Vec<u8>> {
    match decompress_any(blob)? {
        Decoded::Bytes(b) => Ok(b),
        // Python's `decompress` returns the utf-8 string for TEXT; the bytes
        // API instead reports the mode mismatch.
        Decoded::Text(_) => Err(Error::WrongApi(MODE_TEXT)),
        Decoded::Numeric(_) => Err(Error::WrongApi(MODE_NUMERIC)),
    }
}

pub(crate) fn decompress_text(blob: &[u8]) -> Result<String> {
    match decompress_any(blob)? {
        Decoded::Text(s) => Ok(s),
        Decoded::Bytes(_) => Err(Error::WrongApi(MODE_RAW)),
        Decoded::Numeric(_) => Err(Error::WrongApi(MODE_NUMERIC)),
    }
}

pub(crate) fn decompress_numeric(blob: &[u8]) -> Result<Vec<Column>> {
    let mode = parse_head(blob)?;
    if mode != MODE_NUMERIC {
        return Err(Error::WrongApi(mode));
    }
    numeric_decode(&blob[6..])
}

pub(crate) fn inspect(blob: &[u8]) -> Result<Header> {
    let mode = parse_head(blob)?;
    let (backend, ncol) = match mode {
        MODE_RAW | MODE_TEXT => {
            if blob.len() < 7 {
                return Err(Error::Truncated);
            }
            (blob[6], None)
        }
        MODE_NUMERIC => {
            if blob.len() < 8 {
                return Err(Error::Truncated);
            }
            (blob[6], Some(blob[7]))
        }
        other => return Err(Error::UnknownMode(other)),
    };
    Ok(Header {
        version: VERSION,
        mode,
        backend,
        ncol,
    })
}
