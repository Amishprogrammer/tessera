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
const ANS_FRAME: u8 = 7;
const ANS_DELTA: u8 = 8;
const ANS_DICT: u8 = 9;
const ANS_DICT_DELTA: u8 = 10;
const ANS_CENTER: u8 = 11;
const QBIN: u8 = 12;
const DICT_CAP: usize = 256; // max distinct values for the dictionary codec
const QBIN_CAP: usize = 4096; // max distinct values for the quantile-bin codec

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

// Order-preserving bijection f64-bits <-> u64, so float offset codecs can run
// on the integer machinery and keep IEEE ordering (clustered floats -> small
// integer residuals). Pure bit ops => bit-exact for -0.0 / NaN.
#[inline]
fn float_to_sortable(bits: u64) -> u64 {
    if bits >> 63 == 1 {
        !bits
    } else {
        bits | (1u64 << 63)
    }
}
#[inline]
fn sortable_to_float(s: u64) -> u64 {
    if s >> 63 == 1 {
        s & !(1u64 << 63)
    } else {
        !s
    }
}
// Order-preserving map for signed ints (flip the sign bit), so QBIN can run on
// the same u64 machinery for ints and floats alike.
#[inline]
fn int_to_sortable(v: i64) -> u64 {
    (v as u64) ^ (1u64 << 63)
}
#[inline]
fn sortable_to_int(s: u64) -> u64 {
    s ^ (1u64 << 63)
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

#[inline]
fn zigzag(d: i64) -> u64 {
    (d.wrapping_shl(1) ^ (d >> 63)) as u64
}

// MSB-first fixed-width bit packing, matching numpy.packbits / codecs._bitpack.
fn bitpack(vals: &[u64], bits: u32) -> Vec<u8> {
    if bits == 0 || vals.is_empty() {
        return Vec::new();
    }
    let total = vals.len() * bits as usize;
    let mut out = vec![0u8; total.div_ceil(8)];
    let mut bp = 0usize;
    for &v in vals {
        for j in (0..bits).rev() {
            if (v >> j) & 1 == 1 {
                out[bp >> 3] |= 0x80 >> (bp & 7);
            }
            bp += 1;
        }
    }
    out
}

// Rust encoders for the FOR family (byte-identical to codecs.py so blobs port).
fn enc_for(block: &[u8], m: usize) -> Vec<u8> {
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

fn enc_dfor(block: &[u8], m: usize) -> Vec<u8> {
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

// ===== static rANS (12-bit probabilities, 32-bit state, byte renorm) ===== //
const PROB_BITS: u32 = 12;
const PROB_M: u32 = 1 << PROB_BITS;
const RANS_L: u32 = 1 << 23;

fn normalize_freqs(counts: &[u32]) -> Vec<u32> {
    let total: u64 = counts.iter().map(|&c| c as u64).sum();
    let mut freqs = vec![0u32; counts.len()];
    if total == 0 {
        return freqs;
    }
    let mut acc = 0u32;
    for (s, &cnt) in counts.iter().enumerate() {
        if cnt == 0 {
            continue;
        }
        let mut f = ((cnt as u64 * PROB_M as u64) / total) as u32;
        if f == 0 {
            f = 1;
        }
        freqs[s] = f;
        acc += f;
    }
    // fix rounding by adjusting the largest-frequency symbol
    let mut maxs = 0usize;
    for s in 0..freqs.len() {
        if freqs[s] > freqs[maxs] {
            maxs = s;
        }
    }
    freqs[maxs] = (freqs[maxs] as i64 + (PROB_M as i64 - acc as i64)) as u32;
    freqs
}

fn build_cum(freqs: &[u32]) -> Vec<u32> {
    let mut cum = vec![0u32; freqs.len() + 1];
    for s in 0..freqs.len() {
        cum[s + 1] = cum[s] + freqs[s];
    }
    cum
}

fn build_slots(freqs: &[u32], cum: &[u32]) -> Vec<u16> {
    let mut t = vec![0u16; PROB_M as usize];
    for s in 0..freqs.len() {
        for slot in cum[s]..cum[s + 1] {
            t[slot as usize] = s as u16;
        }
    }
    t
}

fn rans_encode(symbols: &[u16], freqs: &[u32], cum: &[u32]) -> Vec<u8> {
    let mut buf: Vec<u8> = Vec::new();
    let mut x: u32 = RANS_L;
    for &sym in symbols.iter().rev() {
        let s = sym as usize;
        let f = freqs[s];
        let x_max = ((RANS_L >> PROB_BITS) << 8).wrapping_mul(f);
        while x >= x_max {
            buf.push((x & 0xff) as u8);
            x >>= 8;
        }
        x = ((x / f) << PROB_BITS) + (x % f) + cum[s];
    }
    buf.extend_from_slice(&x.to_le_bytes());
    buf
}

fn rans_decode(buf: &[u8], n: usize, freqs: &[u32], cum: &[u32], slots: &[u16]) -> Vec<u16> {
    let mut out = vec![0u16; n];
    if n == 0 {
        return out;
    }
    let mut pos = buf.len() - 4;
    let mut x = u32::from_le_bytes(buf[pos..pos + 4].try_into().unwrap());
    for slot in out.iter_mut() {
        let sl = x & (PROB_M - 1);
        let s = slots[sl as usize];
        *slot = s;
        x = freqs[s as usize] * (x >> PROB_BITS) + sl - cum[s as usize];
        while x < RANS_L {
            pos -= 1;
            x = (x << 8) | (buf[pos] as u32);
        }
    }
    out
}

struct BitWriter {
    buf: Vec<u8>,
    cur: u8,
    nbits: u32,
}
impl BitWriter {
    fn new() -> Self {
        Self { buf: Vec::new(), cur: 0, nbits: 0 }
    }
    fn write(&mut self, val: u64, bits: u32) {
        for j in (0..bits).rev() {
            self.cur = (self.cur << 1) | (((val >> j) & 1) as u8);
            self.nbits += 1;
            if self.nbits == 8 {
                self.buf.push(self.cur);
                self.cur = 0;
                self.nbits = 0;
            }
        }
    }
    fn finish(mut self) -> Vec<u8> {
        if self.nbits > 0 {
            self.cur <<= 8 - self.nbits;
            self.buf.push(self.cur);
        }
        self.buf
    }
}

struct BitReader<'a> {
    buf: &'a [u8],
    pos: usize,
}
impl<'a> BitReader<'a> {
    fn new(buf: &'a [u8]) -> Self {
        Self { buf, pos: 0 }
    }
    fn read(&mut self, bits: u32) -> u64 {
        let mut v = 0u64;
        for _ in 0..bits {
            let bit = (self.buf[self.pos >> 3] >> (7 - (self.pos & 7))) & 1;
            v = (v << 1) | bit as u64;
            self.pos += 1;
        }
        v
    }
}

// Bit-length binning: per value emit a magnitude class (rANS-coded) plus the
// low (class-1) offset bits (raw). Near-entropy on clustered residuals.
fn ans_encode_residuals(res: &[u64]) -> Vec<u8> {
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

// Decode residuals; returns (residuals, bytes_consumed).
fn ans_decode_residuals(pl: &[u8], m: usize) -> Vec<u64> {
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

fn enc_ans_frame(block: &[u8], m: usize) -> Vec<u8> {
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

fn dec_ans_frame(pl: &[u8], m: usize, dst: &mut [u8]) {
    let base = i64::from_le_bytes(pl[0..8].try_into().unwrap());
    let baseu = base as u64;
    let res = ans_decode_residuals(&pl[8..], m);
    for i in 0..m {
        wr_u64(dst, i, res[i].wrapping_add(baseu));
    }
}

fn enc_ans_delta(block: &[u8], m: usize) -> Vec<u8> {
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

fn dec_ans_delta(pl: &[u8], m: usize, dst: &mut [u8]) {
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
// for low-cardinality residuals (e.g. a counter's few distinct deltas), where
// it reaches the symbol entropy instead of wasting bits on magnitude offsets.
fn ans_dict_encode(vals: &[u64]) -> Option<Vec<u8>> {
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

fn ans_dict_decode(pl: &[u8], n: usize) -> Vec<u64> {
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

fn enc_ans_dict(block: &[u8], m: usize) -> Option<Vec<u8>> {
    let vals: Vec<u64> = (0..m).map(|i| rd_u64(block, i)).collect();
    ans_dict_encode(&vals)
}

fn dec_ans_dict(pl: &[u8], m: usize, dst: &mut [u8]) {
    let vals = ans_dict_decode(pl, m);
    for i in 0..m {
        wr_u64(dst, i, vals[i]);
    }
}

fn enc_ans_dict_delta(block: &[u8], m: usize) -> Option<Vec<u8>> {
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

fn dec_ans_dict_delta(pl: &[u8], m: usize, dst: &mut [u8]) {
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
// dominant value anywhere in the range collapses to bin 0 (free), unlike the
// min-framed ANS_FRAME which wastes offset bits on a non-extreme dominant value.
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

fn enc_ans_center(block: &[u8], m: usize) -> Vec<u8> {
    let modei = mode_u64(block, m) as i64;
    let res: Vec<u64> = (0..m)
        .map(|i| zigzag(rd_i64(block, i).wrapping_sub(modei)))
        .collect();
    let mut out = (modei as u64).to_le_bytes().to_vec();
    out.extend_from_slice(&ans_encode_residuals(&res));
    out
}

fn dec_ans_center(pl: &[u8], m: usize, dst: &mut [u8]) {
    let modei = u64::from_le_bytes(pl[0..8].try_into().unwrap()) as i64;
    let res = ans_decode_residuals(&pl[8..], m);
    for i in 0..m {
        wr_i64(dst, i, modei.wrapping_add(unzigzag(res[i])));
    }
}

// offset bits to represent any value in [lo, hi]: bit_length(hi - lo)
#[inline]
fn obits(lo: u64, hi: u64) -> u32 {
    let d = hi - lo;
    if d == 0 {
        0
    } else {
        64 - d.leading_zeros()
    }
}

// Quantile-bin codec (the pcodec core). Cost-optimal bins are found by greedy
// agglomerative merging on the sorted distinct (order-preserving) values: start
// one bin per value, repeatedly merge the adjacent pair whose merge most reduces
// total cost = bin-id entropy (rANS) + offset bits + per-bin table overhead.
// A dominant value stays a free singleton bin; clustered outliers share a bin
// with a tight local offset. Runs on sortable u64 for both int and float.
fn enc_qbin(block: &[u8], dtype_code: u8, m: usize) -> Option<Vec<u8>> {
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

fn dec_qbin(pl: &[u8], m: usize, dst: &mut [u8], dtype_code: u8) {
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

/// Offset/self-contained strategy: per block pick the smallest of the FOR and
/// ANS codecs (ints) — these bypass the global entropy pass, so payload size is
/// the true cost. Floats fall back to RAW (friendly wins them in the A/B).
#[pyfunction]
fn encode_offset_column(
    py: Python<'_>,
    data: &[u8],
    dtype_code: u8,
    block_size: usize,
) -> PyResult<(Py<PyBytes>, Py<PyBytes>)> {
    let n = data.len() / 8;
    let mut table: Vec<u8> = Vec::new();
    let mut payloads: Vec<u8> = Vec::new();
    let mut s = 0usize;
    while s < n {
        let m = std::cmp::min(block_size, n - s);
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
    Ok((
        PyBytes::new_bound(py, &table).into(),
        PyBytes::new_bound(py, &payloads).into(),
    ))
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
    dtype_code: u8,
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
            ANS_FRAME => dec_ans_frame(pl, m, dst),
            ANS_DELTA => dec_ans_delta(pl, m, dst),
            ANS_DICT => dec_ans_dict(pl, m, dst),
            ANS_DICT_DELTA => dec_ans_dict_delta(pl, m, dst),
            ANS_CENTER => dec_ans_center(pl, m, dst),
            QBIN => dec_qbin(pl, m, dst, dtype_code),
            other => {
                return Err(pyo3::exceptions::PyValueError::new_err(format!(
                    "unknown codec id {other}"
                )))
            }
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
    Ok(PyBytes::new_bound(py, &out).into())
}

#[pymodule]
fn _native(_py: Python<'_>, m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(encode_column, m)?)?;
    m.add_function(wrap_pyfunction!(encode_offset_column, m)?)?;
    m.add_function(wrap_pyfunction!(decode_column, m)?)?;
    Ok(())
}
