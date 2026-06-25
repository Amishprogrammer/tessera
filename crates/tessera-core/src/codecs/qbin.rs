//! Quantile-bin codec (the pcodec core), lifted verbatim from
//! `native/src/lib.rs`. Cost-optimal bins via greedy agglomerative merging on
//! the sorted distinct (order-preserving) values. Runs on sortable u64 for both
//! int and float.

use super::bits::{rd_u64, wr_u64, BitReader, BitWriter};
use super::forref::obits;
use super::rans::{build_cum, build_slots, normalize_freqs, rans_decode, rans_encode};
use super::transform::{float_to_sortable, int_to_sortable, sortable_to_float, sortable_to_int};

pub(crate) const QBIN_CAP: usize = 4096; // max distinct values for the quantile-bin codec

pub(crate) fn enc_qbin(block: &[u8], dtype_code: u8, m: usize) -> Option<Vec<u8>> {
    if m == 0 {
        return None;
    }
    let sv: Vec<u64> = (0..m)
        .map(|i| {
            let u = rd_u64(block, i);
            if dtype_code == 0 {
                int_to_sortable(u as i64)
            } else {
                float_to_sortable(u)
            }
        })
        .collect();
    let mut sorted = sv.clone();
    sorted.sort_unstable();
    let mut blo: Vec<u64> = Vec::new();
    let mut bhi: Vec<u64> = Vec::new();
    let mut bw: Vec<u64> = Vec::new();
    for &x in &sorted {
        if blo.last() == Some(&x) {
            *bw.last_mut().unwrap() += 1;
        } else {
            blo.push(x);
            bhi.push(x);
            bw.push(1);
        }
    }
    if blo.len() > QBIN_CAP {
        return None; // high cardinality: binning won't pay (let other codecs win)
    }
    let log2n = (m as f64).log2();
    let binbits = |lo: u64, hi: u64, w: u64| -> f64 {
        let wf = w as f64;
        wf * (log2n - wf.log2()) + wf * (obits(lo, hi) as f64) + 88.0
    };
    // greedy merge while the best adjacent merge reduces total cost
    loop {
        if bw.len() <= 1 {
            break;
        }
        let mut best_i = usize::MAX;
        let mut best_delta = -1e-9_f64;
        for i in 0..bw.len() - 1 {
            let delta = binbits(blo[i], bhi[i + 1], bw[i] + bw[i + 1])
                - binbits(blo[i], bhi[i], bw[i])
                - binbits(blo[i + 1], bhi[i + 1], bw[i + 1]);
            if delta < best_delta {
                best_delta = delta;
                best_i = i;
            }
        }
        if best_i == usize::MAX {
            break;
        }
        bhi[best_i] = bhi[best_i + 1];
        bw[best_i] += bw[best_i + 1];
        blo.remove(best_i + 1);
        bhi.remove(best_i + 1);
        bw.remove(best_i + 1);
    }
    let nbins = bw.len();
    let obv: Vec<u32> = (0..nbins).map(|b| obits(blo[b], bhi[b])).collect();
    let mut binid = vec![0u16; m];
    for i in 0..m {
        binid[i] = (blo.partition_point(|&x| x <= sv[i]) - 1) as u16;
    }
    let counts: Vec<u32> = bw.iter().map(|&w| w as u32).collect();
    let freqs = normalize_freqs(&counts);
    let cum = build_cum(&freqs);
    let rans = rans_encode(&binid, &freqs, &cum);
    let mut ow = BitWriter::new();
    for i in 0..m {
        let b = binid[i] as usize;
        if obv[b] > 0 {
            ow.write(sv[i] - blo[b], obv[b]);
        }
    }
    let offs = ow.finish();
    let mut out = (nbins as u16).to_le_bytes().to_vec();
    for b in 0..nbins {
        out.extend_from_slice(&blo[b].to_le_bytes());
        out.push(obv[b] as u8);
        out.extend_from_slice(&(freqs[b] as u16).to_le_bytes());
    }
    out.extend_from_slice(&(rans.len() as u32).to_le_bytes());
    out.extend_from_slice(&rans);
    out.extend_from_slice(&offs);
    Some(out)
}

pub(crate) fn dec_qbin(pl: &[u8], m: usize, dst: &mut [u8], dtype_code: u8) {
    let nbins = u16::from_le_bytes(pl[0..2].try_into().unwrap()) as usize;
    let mut o = 2;
    let mut blo = vec![0u64; nbins];
    let mut obv = vec![0u32; nbins];
    let mut freqs = vec![0u32; nbins];
    for b in 0..nbins {
        blo[b] = u64::from_le_bytes(pl[o..o + 8].try_into().unwrap());
        obv[b] = pl[o + 8] as u32;
        freqs[b] = u16::from_le_bytes(pl[o + 9..o + 11].try_into().unwrap()) as u32;
        o += 11;
    }
    let cum = build_cum(&freqs);
    let slots = build_slots(&freqs, &cum);
    let rans_len = u32::from_le_bytes(pl[o..o + 4].try_into().unwrap()) as usize;
    o += 4;
    let binid = rans_decode(&pl[o..o + rans_len], m, &freqs, &cum, &slots);
    o += rans_len;
    let mut br = BitReader::new(&pl[o..]);
    for i in 0..m {
        let b = binid[i] as usize;
        let off = if obv[b] > 0 { br.read(obv[b]) } else { 0 };
        let sval = blo[b] + off;
        let out = if dtype_code == 0 {
            sortable_to_int(sval)
        } else {
            sortable_to_float(sval)
        };
        wr_u64(dst, i, out);
    }
}
