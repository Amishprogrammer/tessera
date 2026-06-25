//! Order-preserving int/float<->sortable maps, the "friendly" per-block codecs
//! (DELTA/DOD/XOR/RLE), and the order-0 entropy selection cost. Lifted verbatim
//! from `native/src/lib.rs`.

use super::bits::{rd_i64, rd_u64, wr_i64, wr_u64};

// Order-preserving bijection f64-bits <-> u64, so float offset codecs can run
// on the integer machinery and keep IEEE ordering (clustered floats -> small
// integer residuals). Pure bit ops => bit-exact for -0.0 / NaN.
#[inline]
pub(crate) fn float_to_sortable(bits: u64) -> u64 {
    if bits >> 63 == 1 {
        !bits
    } else {
        bits | (1u64 << 63)
    }
}
#[inline]
pub(crate) fn sortable_to_float(s: u64) -> u64 {
    if s >> 63 == 1 {
        s & !(1u64 << 63)
    } else {
        !s
    }
}
// Order-preserving map for signed ints (flip the sign bit), so QBIN can run on
// the same u64 machinery for ints and floats alike.
#[inline]
pub(crate) fn int_to_sortable(v: i64) -> u64 {
    (v as u64) ^ (1u64 << 63)
}
#[inline]
pub(crate) fn sortable_to_int(s: u64) -> u64 {
    s ^ (1u64 << 63)
}

// ---- encoders: block bytes -> payload bytes (match codecs.py exactly) ----
pub(crate) fn enc_delta(block: &[u8]) -> Vec<u8> {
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

pub(crate) fn enc_dod(block: &[u8]) -> Vec<u8> {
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

pub(crate) fn enc_xor(block: &[u8]) -> Vec<u8> {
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

pub(crate) fn enc_rle(block: &[u8]) -> Vec<u8> {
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
pub(crate) fn cost(payload: &[u8]) -> f64 {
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
pub(crate) fn dec_delta(pl: &[u8], m: usize, dst: &mut [u8]) {
    let mut acc = 0i64;
    for i in 0..m {
        acc = acc.wrapping_add(rd_i64(pl, i));
        wr_i64(dst, i, acc);
    }
}
pub(crate) fn dec_dod(pl: &[u8], m: usize, dst: &mut [u8]) {
    let mut a = 0i64;
    let mut b = 0i64;
    for i in 0..m {
        a = a.wrapping_add(rd_i64(pl, i));
        b = b.wrapping_add(a);
        wr_i64(dst, i, b);
    }
}
pub(crate) fn dec_xor(pl: &[u8], m: usize, dst: &mut [u8]) {
    let mut acc = 0u64;
    for i in 0..m {
        acc ^= rd_u64(pl, i);
        wr_u64(dst, i, acc);
    }
}
pub(crate) fn dec_rle(pl: &[u8], _m: usize, dst: &mut [u8]) {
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
