//! Native per-block kernels for tessera.
//!
//! The whole per-column block loop (transform + codec selection on encode,
//! inverse on decode) runs here, so Python does no per-block work. The on-disk
//! payload format is byte-identical to the pure-Python kernels in `codecs.py`,
//! so blobs are portable between the two paths.
//!
//! Selection oracle: order-0 (byte-histogram) entropy of each candidate's
//! payload — a cheap stand-in for the real entropy backend, avoiding a callback
//! into Python's zlib. The chosen codec may differ from the pure path, but both
//! round-trip identically.
use pyo3::prelude::*;
use pyo3::types::PyBytes;

const RAW: u8 = 0;
const DELTA: u8 = 1;
const DOD: u8 = 2;
const XOR: u8 = 3;
const RLE: u8 = 4;
const FOR: u8 = 5;
const DELTA_FOR: u8 = 6;

#[inline]
fn rd_u64(b: &[u8], i: usize) -> u64 {
    u64::from_le_bytes(b[i * 8..i * 8 + 8].try_into().unwrap())
}
#[inline]
fn rd_i64(b: &[u8], i: usize) -> i64 {
    i64::from_le_bytes(b[i * 8..i * 8 + 8].try_into().unwrap())
}
#[inline]
fn wr_u64(b: &mut [u8], i: usize, v: u64) {
    b[i * 8..i * 8 + 8].copy_from_slice(&v.to_le_bytes());
}
#[inline]
fn wr_i64(b: &mut [u8], i: usize, v: i64) {
    b[i * 8..i * 8 + 8].copy_from_slice(&v.to_le_bytes());
}

// ---- encoders: block bytes -> payload bytes (match codecs.py exactly) ----
fn enc_delta(block: &[u8]) -> Vec<u8> {
    let m = block.len() / 8;
    let mut out = vec![0u8; block.len()];
    let mut prev = 0i64;
    for i in 0..m {
        let v = rd_i64(block, i);
        wr_i64(&mut out, i, if i == 0 { v } else { v.wrapping_sub(prev) });
        prev = v;
    }
    out
}

fn enc_dod(block: &[u8]) -> Vec<u8> {
    let m = block.len() / 8;
    let mut d = vec![0i64; m];
    let mut prev = 0i64;
    for i in 0..m {
        let v = rd_i64(block, i);
        d[i] = if i == 0 { v } else { v.wrapping_sub(prev) };
        prev = v;
    }
    let mut out = vec![0u8; block.len()];
    let mut pd = 0i64;
    for i in 0..m {
        wr_i64(&mut out, i, if i == 0 { d[i] } else { d[i].wrapping_sub(pd) });
        pd = d[i];
    }
    out
}

fn enc_xor(block: &[u8]) -> Vec<u8> {
    let m = block.len() / 8;
    let mut out = vec![0u8; block.len()];
    let mut prev = 0u64;
    for i in 0..m {
        let u = rd_u64(block, i);
        wr_u64(&mut out, i, if i == 0 { u } else { u ^ prev });
        prev = u;
    }
    out
}

fn enc_rle(block: &[u8]) -> Vec<u8> {
    let m = block.len() / 8;
    let mut values: Vec<u64> = Vec::new();
    let mut counts: Vec<i64> = Vec::new();
    if m > 0 {
        let mut cur = rd_u64(block, 0);
        let mut cnt: i64 = 1;
        for i in 1..m {
            let u = rd_u64(block, i);
            if u == cur {
                cnt += 1;
            } else {
                values.push(cur);
                counts.push(cnt);
                cur = u;
                cnt = 1;
            }
        }
        values.push(cur);
        counts.push(cnt);
    }
    let mut out = Vec::with_capacity(4 + values.len() * 16);
    out.extend_from_slice(&(values.len() as u32).to_le_bytes());
    for v in &values {
        out.extend_from_slice(&v.to_le_bytes());
    }
    for c in &counts {
        out.extend_from_slice(&c.to_le_bytes());
    }
    out
}

/// Order-0 entropy (bits) of a payload — the selection cost; lower is better.
fn cost(payload: &[u8]) -> f64 {
    if payload.is_empty() {
        return 0.0;
    }
    let mut hist = [0u32; 256];
    for &b in payload {
        hist[b as usize] += 1;
    }
    let n = payload.len() as f64;
    let mut bits = 0.0f64;
    for &h in hist.iter() {
        if h > 0 {
            let p = h as f64 / n;
            bits -= (h as f64) * p.log2();
        }
    }
    bits
}

// ---- decoders: payload bytes -> m values written into dst (m*8 bytes) ----
fn dec_delta(pl: &[u8], m: usize, dst: &mut [u8]) {
    let mut acc = 0i64;
    for i in 0..m {
        acc = acc.wrapping_add(rd_i64(pl, i));
        wr_i64(dst, i, acc);
    }
}
fn dec_dod(pl: &[u8], m: usize, dst: &mut [u8]) {
    let mut a = 0i64;
    let mut b = 0i64;
    for i in 0..m {
        a = a.wrapping_add(rd_i64(pl, i));
        b = b.wrapping_add(a);
        wr_i64(dst, i, b);
    }
}
fn dec_xor(pl: &[u8], m: usize, dst: &mut [u8]) {
    let mut acc = 0u64;
    for i in 0..m {
        acc ^= rd_u64(pl, i);
        wr_u64(dst, i, acc);
    }
}
fn dec_rle(pl: &[u8], _m: usize, dst: &mut [u8]) {
    let nr = u32::from_le_bytes(pl[0..4].try_into().unwrap()) as usize;
    let voff = 4;
    let coff = 4 + nr * 8;
    let mut k = 0usize;
    for r in 0..nr {
        let v = u64::from_le_bytes(pl[voff + r * 8..voff + r * 8 + 8].try_into().unwrap());
        let c = i64::from_le_bytes(pl[coff + r * 8..coff + r * 8 + 8].try_into().unwrap());
        for _ in 0..c {
            wr_u64(dst, k, v);
            k += 1;
        }
    }
}

// MSB-first bit unpacking, matching numpy.packbits / codecs._bitpack.
fn bitunpack(buf: &[u8], n: usize, bits: u32) -> Vec<u64> {
    let mut out = vec![0u64; n];
    if bits == 0 {
        return out;
    }
    let mut bitpos = 0usize;
    for slot in out.iter_mut() {
        let mut v = 0u64;
        for _ in 0..bits {
            let bit = (buf[bitpos >> 3] >> (7 - (bitpos & 7))) & 1;
            v = (v << 1) | bit as u64;
            bitpos += 1;
        }
        *slot = v;
    }
    out
}

#[inline]
fn unzigzag(z: u64) -> i64 {
    ((z >> 1) as i64) ^ -((z & 1) as i64)
}

fn dec_for(pl: &[u8], m: usize, dst: &mut [u8]) {
    let lo = i64::from_le_bytes(pl[0..8].try_into().unwrap());
    let bits = pl[8] as u32;
    let r = bitunpack(&pl[9..], m, bits);
    let lou = lo as u64;
    for i in 0..m {
        wr_u64(dst, i, r[i].wrapping_add(lou));
    }
}

fn dec_dfor(pl: &[u8], m: usize, dst: &mut [u8]) {
    let v0 = i64::from_le_bytes(pl[0..8].try_into().unwrap());
    let loz = u64::from_le_bytes(pl[8..16].try_into().unwrap());
    let bits = pl[16] as u32;
    if m == 0 {
        return;
    }
    wr_i64(dst, 0, v0);
    if m == 1 {
        return;
    }
    let r = bitunpack(&pl[17..], m - 1, bits);
    let mut acc = v0;
    for i in 0..m - 1 {
        acc = acc.wrapping_add(unzigzag(r[i].wrapping_add(loz)));
        wr_i64(dst, i + 1, acc);
    }
}

/// Transform every block of one column and pick the cheapest codec per block.
/// Returns (table, payloads): table is (codec u8, plen u32-le) per block.
#[pyfunction]
fn encode_column(
    py: Python<'_>,
    data: &[u8],
    dtype_code: u8,
    block_size: usize,
    _exhaustive: bool,
) -> PyResult<(Py<PyBytes>, Py<PyBytes>)> {
    let n = data.len() / 8;
    let cands: &[u8] = if dtype_code == 0 {
        &[DOD, DELTA, RLE]
    } else {
        &[XOR, RLE]
    };
    let mut table: Vec<u8> = Vec::new();
    let mut payloads: Vec<u8> = Vec::new();
    let mut s = 0usize;
    while s < n {
        let m = std::cmp::min(block_size, n - s);
        let block = &data[s * 8..(s + m) * 8];
        // RAW is the baseline candidate (always lossless, no transform).
        let mut best_id = RAW;
        let mut best_pl = block.to_vec();
        let mut best_cost = cost(&best_pl);
        for &cid in cands {
            let pl = match cid {
                DELTA => enc_delta(block),
                DOD => enc_dod(block),
                XOR => enc_xor(block),
                RLE => enc_rle(block),
                _ => continue,
            };
            let c = cost(&pl);
            if c < best_cost {
                best_cost = c;
                best_id = cid;
                best_pl = pl;
            }
        }
        table.push(best_id);
        table.extend_from_slice(&(best_pl.len() as u32).to_le_bytes());
        payloads.extend_from_slice(&best_pl);
        s += m;
    }
    Ok((
        PyBytes::new_bound(py, &table).into(),
        PyBytes::new_bound(py, &payloads).into(),
    ))
}

/// Invert one column from its (table, payloads); returns the column bytes.
#[pyfunction]
fn decode_column(
    py: Python<'_>,
    table: &[u8],
    payloads: &[u8],
    n: usize,
    block_size: usize,
    _dtype_code: u8,
) -> PyResult<Py<PyBytes>> {
    let mut out = vec![0u8; n * 8];
    let mut s = 0usize;
    let mut ti = 0usize;
    let mut po = 0usize;
    while s < n {
        let m = std::cmp::min(block_size, n - s);
        let cid = table[ti];
        let plen = u32::from_le_bytes(table[ti + 1..ti + 5].try_into().unwrap()) as usize;
        ti += 5;
        let pl = &payloads[po..po + plen];
        po += plen;
        let dst = &mut out[s * 8..(s + m) * 8];
        match cid {
            RAW => dst.copy_from_slice(pl),
            DELTA => dec_delta(pl, m, dst),
            DOD => dec_dod(pl, m, dst),
            XOR => dec_xor(pl, m, dst),
            RLE => dec_rle(pl, m, dst),
            FOR => dec_for(pl, m, dst),
            DELTA_FOR => dec_dfor(pl, m, dst),
            other => {
                return Err(pyo3::exceptions::PyValueError::new_err(format!(
                    "unknown codec id {other}"
                )))
            }
        }
        s += m;
    }
    Ok(PyBytes::new_bound(py, &out).into())
}

#[pymodule]
fn _native(_py: Python<'_>, m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(encode_column, m)?)?;
    m.add_function(wrap_pyfunction!(decode_column, m)?)?;
    Ok(())
}
