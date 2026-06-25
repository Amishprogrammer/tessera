//! Numeric body: the per-column friendly-vs-offset A/B selection and the
//! best-of-backend global pass. Ported from `_numeric_body` / `_numeric_decode`
//! in `src/tessera/api.py`, reproducing Python's byte-exact output: same codec
//! choices and same backend selection => same blob.

use crate::backends::{self, LZMA, NONE, ZSTD};
use crate::codecs::{decode_column, encode_column, encode_offset_column};
use crate::error::{Error, Result};
use crate::Column;

/// 64K samples/block (pcodec's page size; the knee of the ratio curve). Stored
/// in the blob so it can change.
pub(crate) const BLOCK_SIZE: u32 = 65536;

/// dtype code: 0 = int64, 1 = float64.
pub(crate) fn dtype_code(col: &Column) -> u8 {
    match col {
        Column::I64(_) => 0,
        Column::F64(_) => 1,
    }
}

fn col_len(col: &Column) -> usize {
    match col {
        Column::I64(v) => v.len(),
        Column::F64(v) => v.len(),
    }
}

/// Little-endian byte image of a column (numpy `tobytes()` layout).
fn col_bytes(col: &Column) -> Vec<u8> {
    match col {
        Column::I64(v) => {
            let mut out = vec![0u8; v.len() * 8];
            for (i, &x) in v.iter().enumerate() {
                out[i * 8..i * 8 + 8].copy_from_slice(&x.to_le_bytes());
            }
            out
        }
        Column::F64(v) => {
            let mut out = vec![0u8; v.len() * 8];
            for (i, &x) in v.iter().enumerate() {
                out[i * 8..i * 8 + 8].copy_from_slice(&x.to_bits().to_le_bytes());
            }
            out
        }
    }
}

fn bytes_to_col(bytes: &[u8], code: u8) -> Column {
    let n = bytes.len() / 8;
    match code {
        0 => {
            let mut v = Vec::with_capacity(n);
            for i in 0..n {
                v.push(i64::from_le_bytes(bytes[i * 8..i * 8 + 8].try_into().unwrap()));
            }
            Column::I64(v)
        }
        _ => {
            let mut v = Vec::with_capacity(n);
            for i in 0..n {
                v.push(f64::from_bits(u64::from_le_bytes(
                    bytes[i * 8..i * 8 + 8].try_into().unwrap(),
                )));
            }
            Column::F64(v)
        }
    }
}

/// The numeric best-of-backend candidate set, in Python's iteration order
/// (`_NUM_BACKENDS = ["none","zstd","lzma"]`). Ties resolve to the earliest in
/// this order (strict-less replacement), exactly as `_numeric_body`. On a build
/// without `native-codecs`, zstd ENCODE is unavailable and is skipped (the same
/// blob still decodes everywhere via ruzstd).
const NUM_BACKENDS: [u8; 3] = [NONE, ZSTD, LZMA];

/// Build a MODE_NUMERIC body (everything after the mode byte). `ab_backend` is
/// the backend used to measure friendly-vs-offset true size (Python passes the
/// `backend=` arg, default lzma).
pub(crate) fn numeric_body(cols: &[Column], ab_backend: u8, exhaustive: bool) -> Result<Vec<u8>> {
    if cols.is_empty() {
        return Err(Error::UnequalColumns);
    }
    let n = col_len(&cols[0]);
    if cols.iter().any(|c| col_len(c) != n) {
        return Err(Error::UnequalColumns);
    }
    let codes: Vec<u8> = cols.iter().map(dtype_code).collect();
    let bs = BLOCK_SIZE as usize;
    let nblk = if n == 0 { 0 } else { n.div_ceil(bs) } as u32;

    let mut tparts: Vec<u8> = Vec::new();
    let mut pparts: Vec<u8> = Vec::new();
    for (ci, col) in cols.iter().enumerate() {
        let code = codes[ci];
        let data = col_bytes(col);
        // friendly strategy (native kernels: order-0 entropy oracle).
        let (mut t, mut p) = encode_column(&data, code, bs, exhaustive);
        // offset strategy: self-packed codecs that bypass the global pass. Keep
        // it if it squeezes smaller for this column (measured with ab_backend).
        if exhaustive {
            let (to, po) = encode_offset_column(&data, code, bs);
            let off_sz = backends::squeeze(&po, ab_backend)?.len();
            let fri_sz = backends::squeeze(&p, ab_backend)?.len();
            if off_sz < fri_sz {
                t = to;
                p = po;
            }
        }
        tparts.extend_from_slice(&t);
        pparts.extend_from_slice(&p);
    }

    // inner = struct.pack("<III", n, nblk, BLOCK_SIZE) + table + payloads
    let mut inner = Vec::with_capacity(12 + tparts.len() + pparts.len());
    inner.extend_from_slice(&(n as u32).to_le_bytes());
    inner.extend_from_slice(&nblk.to_le_bytes());
    inner.extend_from_slice(&BLOCK_SIZE.to_le_bytes());
    inner.extend_from_slice(&tparts);
    inner.extend_from_slice(&pparts);

    // best-of-backend for the global pass; strict-less replacement preserves
    // Python's earliest-wins tie behaviour.
    let mut best_bid: Option<u8> = None;
    let mut best_body: Vec<u8> = Vec::new();
    for &bname in NUM_BACKENDS.iter() {
        if !backends::can_encode(bname) {
            continue;
        }
        let comp = backends::squeeze(&inner, bname)?;
        if best_bid.is_none() || comp.len() < best_body.len() {
            best_bid = Some(bname);
            best_body = comp;
        }
    }
    let best_bid = best_bid.expect("at least `none` is always available");

    // body = bytes([backend, ncol]) + codes + best_body
    let mut body = Vec::with_capacity(2 + codes.len() + best_body.len());
    body.push(best_bid);
    body.push(cols.len() as u8);
    body.extend_from_slice(&codes);
    body.extend_from_slice(&best_body);
    Ok(body)
}

/// Decode a MODE_NUMERIC body (everything after the mode byte).
pub(crate) fn numeric_decode(body: &[u8]) -> Result<Vec<Column>> {
    if body.len() < 2 {
        return Err(Error::Truncated);
    }
    let bid = body[0];
    let ncol = body[1] as usize;
    let mut off = 2;
    if off + ncol > body.len() {
        return Err(Error::Truncated);
    }
    let codes: Vec<u8> = body[off..off + ncol].to_vec();
    for &c in &codes {
        if c > 1 {
            return Err(Error::BadDtype(c));
        }
    }
    off += ncol;
    let inner = backends::unsqueeze(&body[off..], bid)?;

    if inner.len() < 12 {
        return Err(Error::Truncated);
    }
    let n = u32::from_le_bytes(inner[0..4].try_into().unwrap()) as usize;
    let nblk = u32::from_le_bytes(inner[4..8].try_into().unwrap()) as usize;
    let bsize = u32::from_le_bytes(inner[8..12].try_into().unwrap()) as usize;
    let tbl_sz = ncol * nblk * 5;
    if 12 + tbl_sz > inner.len() {
        return Err(Error::Truncated);
    }
    let table_all = &inner[12..12 + tbl_sz];
    let payloads_all = &inner[12 + tbl_sz..];

    let mut cols = Vec::with_capacity(ncol);
    let mut po = 0usize;
    for ci in 0..ncol {
        let tcol = &table_all[ci * nblk * 5..(ci + 1) * nblk * 5];
        // sum payload lengths declared in this column's table
        let mut plen_sum = 0usize;
        for k in 0..nblk {
            let plen = u32::from_le_bytes(tcol[k * 5 + 1..k * 5 + 5].try_into().unwrap()) as usize;
            plen_sum += plen;
        }
        if po + plen_sum > payloads_all.len() {
            return Err(Error::Truncated);
        }
        let pcol = &payloads_all[po..po + plen_sum];
        po += plen_sum;
        let out = decode_column(tcol, pcol, n, bsize, codes[ci])?;
        cols.push(bytes_to_col(&out, codes[ci]));
    }
    Ok(cols)
}
