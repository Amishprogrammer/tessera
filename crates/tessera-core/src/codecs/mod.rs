//! Per-block codec kernels, lifted verbatim from `native/src/lib.rs` (the PyO3
//! `encode_column` / `encode_offset_column` / `decode_column` bodies, minus the
//! Python glue). The on-disk payload format is byte-identical to both the
//! pure-Python kernels in `codecs.py` and the native extension, so blobs port.

mod ans;
mod bits;
mod forref;
mod qbin;
mod rans;
mod transform;

use crate::error::Error;
use ans::{
    dec_ans_center, dec_ans_delta, dec_ans_dict, dec_ans_dict_delta, dec_ans_frame, enc_ans_center,
    enc_ans_delta, enc_ans_dict, enc_ans_dict_delta, enc_ans_frame,
};
use bits::{rd_u64, wr_u64};
use forref::{dec_dfor, dec_for, enc_dfor, enc_for};
use qbin::{dec_qbin, enc_qbin};
use transform::{
    cost, dec_delta, dec_dod, dec_rle, dec_xor, enc_delta, enc_dod, enc_rle, enc_xor,
    float_to_sortable, sortable_to_float,
};

pub(crate) const RAW: u8 = 0;
pub(crate) const DELTA: u8 = 1;
pub(crate) const DOD: u8 = 2;
pub(crate) const XOR: u8 = 3;
pub(crate) const RLE: u8 = 4;
pub(crate) const FOR: u8 = 5;
pub(crate) const DELTA_FOR: u8 = 6;
pub(crate) const ANS_FRAME: u8 = 7;
pub(crate) const ANS_DELTA: u8 = 8;
pub(crate) const ANS_DICT: u8 = 9;
pub(crate) const ANS_DICT_DELTA: u8 = 10;
pub(crate) const ANS_CENTER: u8 = 11;
pub(crate) const QBIN: u8 = 12;

/// Transform every block of one column and pick the cheapest "friendly" codec
/// per block by order-0 entropy. Returns (table, payloads): table is
/// (codec u8, plen u32-le) per block.
pub(crate) fn encode_column(
    data: &[u8],
    dtype_code: u8,
    block_size: usize,
    _exhaustive: bool,
) -> (Vec<u8>, Vec<u8>) {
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
        let m = core::cmp::min(block_size, n - s);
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
    (table, payloads)
}

/// Offset/self-contained strategy: per block pick the smallest of the FOR and
/// ANS codecs (ints) — these bypass the global entropy pass, so payload size is
/// the true cost. Floats run on their order-preserving u64 image.
pub(crate) fn encode_offset_column(
    data: &[u8],
    dtype_code: u8,
    block_size: usize,
) -> (Vec<u8>, Vec<u8>) {
    let n = data.len() / 8;
    let mut table: Vec<u8> = Vec::new();
    let mut payloads: Vec<u8> = Vec::new();
    let mut s = 0usize;
    while s < n {
        let m = core::cmp::min(block_size, n - s);
        let block = &data[s * 8..(s + m) * 8];
        // ints run on the block directly; floats on their order-preserving u64
        // image (codec ids >= FOR signal that the decoder must invert it).
        let owned;
        let buf: &[u8] = if dtype_code == 0 {
            block
        } else {
            let mut sortable = vec![0u8; m * 8];
            for i in 0..m {
                wr_u64(&mut sortable, i, float_to_sortable(rd_u64(block, i)));
            }
            owned = sortable;
            &owned
        };
        let mut cands: Vec<(u8, Vec<u8>)> = Vec::new();
        if dtype_code == 0 {
            cands.push((RAW, block.to_vec()));
        }
        cands.push((FOR, enc_for(buf, m)));
        cands.push((DELTA_FOR, enc_dfor(buf, m)));
        cands.push((ANS_FRAME, enc_ans_frame(buf, m)));
        cands.push((ANS_DELTA, enc_ans_delta(buf, m)));
        cands.push((ANS_CENTER, enc_ans_center(buf, m)));
        if let Some(p) = enc_ans_dict(buf, m) {
            cands.push((ANS_DICT, p));
        }
        if let Some(p) = enc_ans_dict_delta(buf, m) {
            cands.push((ANS_DICT_DELTA, p));
        }
        if let Some(p) = enc_qbin(block, dtype_code, m) {
            cands.push((QBIN, p)); // maps dtype internally; uses the original block
        }
        let best = cands.iter().min_by_key(|c| c.1.len()).unwrap();
        table.push(best.0);
        table.extend_from_slice(&(best.1.len() as u32).to_le_bytes());
        payloads.extend_from_slice(&best.1);
        s += m;
    }
    (table, payloads)
}

/// Invert one column from its (table, payloads); returns the column bytes.
pub(crate) fn decode_column(
    table: &[u8],
    payloads: &[u8],
    n: usize,
    block_size: usize,
    dtype_code: u8,
) -> Result<Vec<u8>, Error> {
    let mut out = vec![0u8; n * 8];
    let mut s = 0usize;
    let mut ti = 0usize;
    let mut po = 0usize;
    while s < n {
        let m = core::cmp::min(block_size, n - s);
        if ti + 5 > table.len() {
            return Err(Error::Truncated);
        }
        let cid = table[ti];
        let plen = u32::from_le_bytes(table[ti + 1..ti + 5].try_into().unwrap()) as usize;
        ti += 5;
        if po + plen > payloads.len() {
            return Err(Error::Truncated);
        }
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
            ANS_FRAME => dec_ans_frame(pl, m, dst),
            ANS_DELTA => dec_ans_delta(pl, m, dst),
            ANS_DICT => dec_ans_dict(pl, m, dst),
            ANS_DICT_DELTA => dec_ans_dict_delta(pl, m, dst),
            ANS_CENTER => dec_ans_center(pl, m, dst),
            QBIN => dec_qbin(pl, m, dst, dtype_code),
            other => return Err(Error::UnknownCodec(other)),
        }
        // float offset codecs ran on the sortable image; invert it. QBIN (and
        // the friendly codecs) handle their own domain, so they're excluded.
        if dtype_code == 1 && cid >= FOR && cid <= ANS_CENTER {
            for i in 0..m {
                wr_u64(dst, i, sortable_to_float(rd_u64(dst, i)));
            }
        }
        s += m;
    }
    Ok(out)
}
