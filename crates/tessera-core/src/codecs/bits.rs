//! Bit/word IO helpers, lifted verbatim from `native/src/lib.rs`.
//!
//! MSB-first fixed-width bit packing/unpacking matches `numpy.packbits` /
//! `codecs._bitpack`, and the little-endian word readers/writers match the
//! numpy view layout. Byte format MUST stay identical — do not "improve" these.

#[inline]
pub(crate) fn rd_u64(b: &[u8], i: usize) -> u64 {
    u64::from_le_bytes(b[i * 8..i * 8 + 8].try_into().unwrap())
}
#[inline]
pub(crate) fn rd_i64(b: &[u8], i: usize) -> i64 {
    i64::from_le_bytes(b[i * 8..i * 8 + 8].try_into().unwrap())
}
#[inline]
pub(crate) fn wr_u64(b: &mut [u8], i: usize, v: u64) {
    b[i * 8..i * 8 + 8].copy_from_slice(&v.to_le_bytes());
}
#[inline]
pub(crate) fn wr_i64(b: &mut [u8], i: usize, v: i64) {
    b[i * 8..i * 8 + 8].copy_from_slice(&v.to_le_bytes());
}

#[inline]
pub(crate) fn zigzag(d: i64) -> u64 {
    (d.wrapping_shl(1) ^ (d >> 63)) as u64
}

#[inline]
pub(crate) fn unzigzag(z: u64) -> i64 {
    ((z >> 1) as i64) ^ -((z & 1) as i64)
}

// MSB-first fixed-width bit packing, matching numpy.packbits / codecs._bitpack.
pub(crate) fn bitpack(vals: &[u64], bits: u32) -> Vec<u8> {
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

// MSB-first bit unpacking, matching numpy.packbits / codecs._bitpack.
pub(crate) fn bitunpack(buf: &[u8], n: usize, bits: u32) -> Vec<u64> {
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

pub(crate) struct BitWriter {
    buf: Vec<u8>,
    cur: u8,
    nbits: u32,
}
impl BitWriter {
    pub(crate) fn new() -> Self {
        Self { buf: Vec::new(), cur: 0, nbits: 0 }
    }
    pub(crate) fn write(&mut self, val: u64, bits: u32) {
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
    pub(crate) fn finish(mut self) -> Vec<u8> {
        if self.nbits > 0 {
            self.cur <<= 8 - self.nbits;
            self.buf.push(self.cur);
        }
        self.buf
    }
}

pub(crate) struct BitReader<'a> {
    buf: &'a [u8],
    pos: usize,
}
impl<'a> BitReader<'a> {
    pub(crate) fn new(buf: &'a [u8]) -> Self {
        Self { buf, pos: 0 }
    }
    pub(crate) fn read(&mut self, bits: u32) -> u64 {
        let mut v = 0u64;
        for _ in 0..bits {
            let bit = (self.buf[self.pos >> 3] >> (7 - (self.pos & 7))) & 1;
            v = (v << 1) | bit as u64;
            self.pos += 1;
        }
        v
    }
}
