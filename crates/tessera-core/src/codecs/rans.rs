//! Static rANS (12-bit probabilities, 32-bit state, byte renorm), lifted
//! verbatim from `native/src/lib.rs`. The pure-Python `_rans_decode` mirrors
//! this exactly, so blobs are portable.

pub(crate) const PROB_BITS: u32 = 12;
pub(crate) const PROB_M: u32 = 1 << PROB_BITS;
pub(crate) const RANS_L: u32 = 1 << 23;

pub(crate) fn normalize_freqs(counts: &[u32]) -> Vec<u32> {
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

pub(crate) fn build_cum(freqs: &[u32]) -> Vec<u32> {
    let mut cum = vec![0u32; freqs.len() + 1];
    for s in 0..freqs.len() {
        cum[s + 1] = cum[s] + freqs[s];
    }
    cum
}

pub(crate) fn build_slots(freqs: &[u32], cum: &[u32]) -> Vec<u16> {
    let mut t = vec![0u16; PROB_M as usize];
    for s in 0..freqs.len() {
        for slot in cum[s]..cum[s + 1] {
            t[slot as usize] = s as u16;
        }
    }
    t
}

pub(crate) fn rans_encode(symbols: &[u16], freqs: &[u32], cum: &[u32]) -> Vec<u8> {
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

pub(crate) fn rans_decode(
    buf: &[u8],
    n: usize,
    freqs: &[u32],
    cum: &[u32],
    slots: &[u16],
) -> Vec<u16> {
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
