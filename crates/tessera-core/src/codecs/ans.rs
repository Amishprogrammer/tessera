//! Bit-length-binning and dictionary rANS codecs (ANS_FRAME / ANS_DELTA /
//! ANS_DICT / ANS_DICT_DELTA / ANS_CENTER), lifted verbatim from
//! `native/src/lib.rs`.

use super::bits::{rd_i64, rd_u64, unzigzag, wr_i64, wr_u64, zigzag, BitReader, BitWriter};
use super::rans::{build_cum, build_slots, normalize_freqs, rans_decode, rans_encode};

pub(crate) const DICT_CAP: usize = 256; // max distinct values for the dictionary codec

// Bit-length binning: per value emit a magnitude class (rANS-coded) plus the
// low (class-1) offset bits (raw). Near-entropy on clustered residuals.
pub(crate) fn ans_encode_residuals(res: &[u64]) -> Vec<u8> {
    let m = res.len();
    let mut bins = vec![0u16; m];
    let mut counts = [0u32; 65];
    let mut maxbin = 0u32;
    for i in 0..m {
        let bl = 64 - res[i].leading_zeros();
        bins[i] = bl as u16;
        counts[bl as usize] += 1;
        if bl > maxbin {
            maxbin = bl;
        }
    }
    let nbins = (maxbin + 1) as usize;
    let freqs = normalize_freqs(&counts[..nbins]);
    let cum = build_cum(&freqs);
    let rans = rans_encode(&bins, &freqs, &cum);
    let mut ow = BitWriter::new();
    for i in 0..m {
        let bl = bins[i] as u32;
        if bl >= 1 {
            ow.write(res[i], bl - 1);
        }
    }
    let offs = ow.finish();
    let mut out = Vec::new();
    out.push(nbins as u8);
    for &f in &freqs {
        out.extend_from_slice(&(f as u16).to_le_bytes());
    }
    out.extend_from_slice(&(rans.len() as u32).to_le_bytes());
    out.extend_from_slice(&rans);
    out.extend_from_slice(&offs);
    out
}

// Decode residuals.
pub(crate) fn ans_decode_residuals(pl: &[u8], m: usize) -> Vec<u64> {
    let nbins = pl[0] as usize;
    let mut o = 1;
    let mut freqs = vec![0u32; nbins];
    for slot in freqs.iter_mut() {
        *slot = u16::from_le_bytes(pl[o..o + 2].try_into().unwrap()) as u32;
        o += 2;
    }
    let cum = build_cum(&freqs);
    let slots = build_slots(&freqs, &cum);
    let rans_len = u32::from_le_bytes(pl[o..o + 4].try_into().unwrap()) as usize;
    o += 4;
    let bins = rans_decode(&pl[o..o + rans_len], m, &freqs, &cum, &slots);
    o += rans_len;
    let mut br = BitReader::new(&pl[o..]);
    let mut res = vec![0u64; m];
    for i in 0..m {
        let bl = bins[i] as u32;
        res[i] = if bl == 0 { 0 } else { (1u64 << (bl - 1)) | br.read(bl - 1) };
    }
    res
}

pub(crate) fn enc_ans_frame(block: &[u8], m: usize) -> Vec<u8> {
    let mut base = i64::MAX;
    for i in 0..m {
        let v = rd_i64(block, i);
        if v < base {
            base = v;
        }
    }
    let baseu = base as u64;
    let res: Vec<u64> = (0..m).map(|i| rd_u64(block, i).wrapping_sub(baseu)).collect();
    let mut out = base.to_le_bytes().to_vec();
    out.extend_from_slice(&ans_encode_residuals(&res));
    out
}

pub(crate) fn dec_ans_frame(pl: &[u8], m: usize, dst: &mut [u8]) {
    let base = i64::from_le_bytes(pl[0..8].try_into().unwrap());
    let baseu = base as u64;
    let res = ans_decode_residuals(&pl[8..], m);
    for i in 0..m {
        wr_u64(dst, i, res[i].wrapping_add(baseu));
    }
}

pub(crate) fn enc_ans_delta(block: &[u8], m: usize) -> Vec<u8> {
    let v0 = if m > 0 { rd_i64(block, 0) } else { 0 };
    if m <= 1 {
        let mut out = v0.to_le_bytes().to_vec();
        out.extend_from_slice(&0u64.to_le_bytes()); // base placeholder
        return out;
    }
    let k = m - 1;
    let mut z: Vec<u64> = (0..k)
        .map(|i| zigzag(rd_i64(block, i + 1).wrapping_sub(rd_i64(block, i))))
        .collect();
    let mut base = u64::MAX;
    for &zz in &z {
        if zz < base {
            base = zz;
        }
    }
    for zz in z.iter_mut() {
        *zz = zz.wrapping_sub(base);
    }
    let mut out = v0.to_le_bytes().to_vec();
    out.extend_from_slice(&base.to_le_bytes());
    out.extend_from_slice(&ans_encode_residuals(&z));
    out
}

pub(crate) fn dec_ans_delta(pl: &[u8], m: usize, dst: &mut [u8]) {
    let v0 = i64::from_le_bytes(pl[0..8].try_into().unwrap());
    if m == 0 {
        return;
    }
    wr_i64(dst, 0, v0);
    if m == 1 {
        return;
    }
    let base = u64::from_le_bytes(pl[8..16].try_into().unwrap());
    let z = ans_decode_residuals(&pl[16..], m - 1);
    let mut acc = v0;
    for i in 0..m - 1 {
        acc = acc.wrapping_add(unzigzag(z[i].wrapping_add(base)));
        wr_i64(dst, i + 1, acc);
    }
}

// Dictionary + rANS: ANS-code value *indices* directly (no offset bits). Best
// for low-cardinality residuals (e.g. a counter's few distinct deltas).
pub(crate) fn ans_dict_encode(vals: &[u64]) -> Option<Vec<u8>> {
    let mut dict: Vec<u64> = vals.to_vec();
    dict.sort_unstable();
    dict.dedup();
    if dict.len() > DICT_CAP {
        return None;
    }
    let nd = dict.len();
    let mut idx = vec![0u16; vals.len()];
    let mut counts = vec![0u32; nd];
    for (i, &v) in vals.iter().enumerate() {
        let k = dict.binary_search(&v).unwrap();
        idx[i] = k as u16;
        counts[k] += 1;
    }
    let freqs = normalize_freqs(&counts);
    let cum = build_cum(&freqs);
    let rans = rans_encode(&idx, &freqs, &cum);
    let mut out = (nd as u16).to_le_bytes().to_vec();
    for &d in &dict {
        out.extend_from_slice(&d.to_le_bytes());
    }
    for &f in &freqs {
        out.extend_from_slice(&(f as u16).to_le_bytes());
    }
    out.extend_from_slice(&rans);
    Some(out)
}

pub(crate) fn ans_dict_decode(pl: &[u8], n: usize) -> Vec<u64> {
    let nd = u16::from_le_bytes(pl[0..2].try_into().unwrap()) as usize;
    let mut o = 2;
    let mut dict = vec![0u64; nd];
    for d in dict.iter_mut() {
        *d = u64::from_le_bytes(pl[o..o + 8].try_into().unwrap());
        o += 8;
    }
    let mut freqs = vec![0u32; nd];
    for f in freqs.iter_mut() {
        *f = u16::from_le_bytes(pl[o..o + 2].try_into().unwrap()) as u32;
        o += 2;
    }
    let cum = build_cum(&freqs);
    let slots = build_slots(&freqs, &cum);
    let idx = rans_decode(&pl[o..], n, &freqs, &cum, &slots);
    idx.iter().map(|&k| dict[k as usize]).collect()
}

pub(crate) fn enc_ans_dict(block: &[u8], m: usize) -> Option<Vec<u8>> {
    let vals: Vec<u64> = (0..m).map(|i| rd_u64(block, i)).collect();
    ans_dict_encode(&vals)
}

pub(crate) fn dec_ans_dict(pl: &[u8], m: usize, dst: &mut [u8]) {
    let vals = ans_dict_decode(pl, m);
    for i in 0..m {
        wr_u64(dst, i, vals[i]);
    }
}

pub(crate) fn enc_ans_dict_delta(block: &[u8], m: usize) -> Option<Vec<u8>> {
    let v0 = if m > 0 { rd_i64(block, 0) } else { 0 };
    if m <= 1 {
        return Some(v0.to_le_bytes().to_vec());
    }
    let k = m - 1;
    let z: Vec<u64> = (0..k)
        .map(|i| zigzag(rd_i64(block, i + 1).wrapping_sub(rd_i64(block, i))))
        .collect();
    let body = ans_dict_encode(&z)?;
    let mut out = v0.to_le_bytes().to_vec();
    out.extend_from_slice(&body);
    Some(out)
}

pub(crate) fn dec_ans_dict_delta(pl: &[u8], m: usize, dst: &mut [u8]) {
    let v0 = i64::from_le_bytes(pl[0..8].try_into().unwrap());
    if m == 0 {
        return;
    }
    wr_i64(dst, 0, v0);
    if m == 1 {
        return;
    }
    let z = ans_dict_decode(&pl[8..], m - 1);
    let mut acc = v0;
    for i in 0..m - 1 {
        acc = acc.wrapping_add(unzigzag(z[i]));
        wr_i64(dst, i + 1, acc);
    }
}

// Mode-centered bins: residual = zigzag(value - most-common-value), so a
// dominant value anywhere in the range collapses to bin 0 (free).
fn mode_u64(block: &[u8], m: usize) -> u64 {
    use std::collections::HashMap;
    let mut h: HashMap<u64, u32> = HashMap::with_capacity(m);
    let mut best = if m > 0 { rd_u64(block, 0) } else { 0 };
    let mut bestc = 0u32;
    for i in 0..m {
        let v = rd_u64(block, i);
        let c = h.entry(v).or_insert(0);
        *c += 1;
        if *c > bestc {
            bestc = *c;
            best = v;
        }
    }
    best
}

pub(crate) fn enc_ans_center(block: &[u8], m: usize) -> Vec<u8> {
    let modei = mode_u64(block, m) as i64;
    let res: Vec<u64> = (0..m)
        .map(|i| zigzag(rd_i64(block, i).wrapping_sub(modei)))
        .collect();
    let mut out = (modei as u64).to_le_bytes().to_vec();
    out.extend_from_slice(&ans_encode_residuals(&res));
    out
}

pub(crate) fn dec_ans_center(pl: &[u8], m: usize, dst: &mut [u8]) {
    let modei = u64::from_le_bytes(pl[0..8].try_into().unwrap()) as i64;
    let res = ans_decode_residuals(&pl[8..], m);
    for i in 0..m {
        wr_i64(dst, i, modei.wrapping_add(unzigzag(res[i])));
    }
}
