//! Frame-of-reference + bit-packing (the offset-coding core of Pcodec/Sprintz).
//! FOR and DELTA_FOR, lifted verbatim from `native/src/lib.rs`.

use super::bits::{bitpack, bitunpack, rd_i64, rd_u64, unzigzag, wr_i64, wr_u64, zigzag};

// offset bits to represent any value in [lo, hi]: bit_length(hi - lo)
#[inline]
pub(crate) fn obits(lo: u64, hi: u64) -> u32 {
    let d = hi - lo;
    if d == 0 {
        0
    } else {
        64 - d.leading_zeros()
    }
}

pub(crate) fn dec_for(pl: &[u8], m: usize, dst: &mut [u8]) {
    let lo = i64::from_le_bytes(pl[0..8].try_into().unwrap());
    let bits = pl[8] as u32;
    let r = bitunpack(&pl[9..], m, bits);
    let lou = lo as u64;
    for i in 0..m {
        wr_u64(dst, i, r[i].wrapping_add(lou));
    }
}

pub(crate) fn dec_dfor(pl: &[u8], m: usize, dst: &mut [u8]) {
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

// Rust encoders for the FOR family (byte-identical to codecs.py so blobs port).
pub(crate) fn enc_for(block: &[u8], m: usize) -> Vec<u8> {
    let mut lo = i64::MAX;
    for i in 0..m {
        let v = rd_i64(block, i);
        if v < lo {
            lo = v;
        }
    }
    let lou = lo as u64;
    let mut r = vec![0u64; m];
    let mut maxr = 0u64;
    for i in 0..m {
        let rr = rd_u64(block, i).wrapping_sub(lou);
        r[i] = rr;
        if rr > maxr {
            maxr = rr;
        }
    }
    let bits = 64 - maxr.leading_zeros();
    let mut out = Vec::new();
    out.extend_from_slice(&lo.to_le_bytes());
    out.push(bits as u8);
    out.extend_from_slice(&bitpack(&r, bits));
    out
}

pub(crate) fn enc_dfor(block: &[u8], m: usize) -> Vec<u8> {
    let v0 = if m > 0 { rd_i64(block, 0) } else { 0 };
    if m <= 1 {
        let mut out = Vec::new();
        out.extend_from_slice(&v0.to_le_bytes());
        out.extend_from_slice(&0u64.to_le_bytes());
        out.push(0u8);
        return out;
    }
    let k = m - 1;
    let mut z = vec![0u64; k];
    for i in 0..k {
        z[i] = zigzag(rd_i64(block, i + 1).wrapping_sub(rd_i64(block, i)));
    }
    let mut loz = u64::MAX;
    for &zz in &z {
        if zz < loz {
            loz = zz;
        }
    }
    let mut maxr = 0u64;
    for i in 0..k {
        z[i] = z[i].wrapping_sub(loz);
        if z[i] > maxr {
            maxr = z[i];
        }
    }
    let bits = 64 - maxr.leading_zeros();
    let mut out = Vec::new();
    out.extend_from_slice(&v0.to_le_bytes());
    out.extend_from_slice(&loz.to_le_bytes());
    out.push(bits as u8);
    out.extend_from_slice(&bitpack(&z, bits));
    out
}
