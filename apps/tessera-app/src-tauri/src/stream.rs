//! Chunked stream container — bounded-RAM compression for arbitrarily large
//! inputs.
//!
//! The single-shot `tessera_core::compress` holds the whole input plus every
//! engine's output in memory, so it does not scale to multi-GB files. This
//! wrapper splits the input into fixed blocks, runs the core codec on each
//! block independently (in parallel across cores), and frames the results so
//! peak memory is `~workers * BLOCK`, regardless of total size.
//!
//! On-disk layout (little-endian):
//! ```text
//!   magic  "TSRZ1\n"            6 bytes
//!   flags  u8                   bit0 = payload is a tar archive (a folder)
//!   total  u64                  original byte length (for progress + ratio)
//!   block  u32                  uncompressed block size used
//!   repeated until EOF:
//!     raw_len  u32              original bytes in this block
//!     comp_len u32              length of the core blob that follows
//!     blob     [comp_len]       a standalone tessera_core RAW/TEXT blob
//! ```
//! Streamed blobs are app-local (the core CLI reads single-shot `.tsr` only);
//! [`is_stream`] lets the decompressor route them, and pre-existing single-shot
//! blobs keep working unchanged.

use std::io::{self, Read, Write};
use std::thread;

use tessera_core::{compress as core_compress, decompress_any, Decoded, Opts};

pub const MAGIC: &[u8; 6] = b"TSRZ1\n";
pub const FLAG_TAR: u8 = 1;

/// 16 MiB blocks: large enough that per-block codec overhead is negligible,
/// small enough that `workers * BLOCK` stays a few hundred MB.
const BLOCK: usize = 16 << 20;

/// Inputs at or below this size use the single-shot core path (better ratio,
/// no framing overhead); larger inputs stream.
pub const STREAM_THRESHOLD: u64 = 64 << 20;

/// Does this blob start with the stream magic?
pub fn is_stream(b: &[u8]) -> bool {
    b.len() >= MAGIC.len() && &b[..MAGIC.len()] == MAGIC
}

fn workers() -> usize {
    thread::available_parallelism().map(|n| n.get().min(8)).unwrap_or(4)
}

/// Read up to `n` bytes, tolerating short reads; returns fewer only at EOF.
fn read_block(r: &mut impl Read, n: usize) -> io::Result<Vec<u8>> {
    let mut buf = vec![0u8; n];
    let mut filled = 0;
    while filled < n {
        let got = r.read(&mut buf[filled..])?;
        if got == 0 {
            break;
        }
        filled += got;
    }
    buf.truncate(filled);
    Ok(buf)
}

/// Compress `reader` (of length `total`) into `dst`, calling `progress(done)`
/// with the running count of original bytes consumed after each block is
/// written. `is_tar` records that the payload is a folder archive.
pub fn compress<R: Read, W: Write>(
    mut reader: R,
    total: u64,
    dst: &mut W,
    opts: &Opts,
    is_tar: bool,
    mut progress: impl FnMut(u64),
) -> Result<u64, String> {
    let mut out_len = 0u64;
    dst.write_all(MAGIC).map_err(ioerr)?;
    dst.write_all(&[if is_tar { FLAG_TAR } else { 0 }]).map_err(ioerr)?;
    dst.write_all(&total.to_le_bytes()).map_err(ioerr)?;
    dst.write_all(&(BLOCK as u32).to_le_bytes()).map_err(ioerr)?;
    out_len += (MAGIC.len() + 1 + 8 + 4) as u64;

    let k = workers();
    let mut done = 0u64;
    loop {
        // gather up to k blocks for this wave
        let mut blocks: Vec<Vec<u8>> = Vec::with_capacity(k);
        for _ in 0..k {
            let b = read_block(&mut reader, BLOCK).map_err(ioerr)?;
            if b.is_empty() {
                break;
            }
            blocks.push(b);
        }
        if blocks.is_empty() {
            break;
        }

        // compress the wave's blocks in parallel, preserving order
        let comps: Vec<Result<Vec<u8>, String>> = thread::scope(|s| {
            let handles: Vec<_> = blocks
                .iter()
                .map(|b| s.spawn(|| compress_block(b, opts)))
                .collect();
            handles.into_iter().map(|h| h.join().unwrap_or_else(|_| Err("worker panicked".into()))).collect()
        });

        for (raw, comp) in blocks.iter().zip(comps) {
            let comp = comp?;
            dst.write_all(&(raw.len() as u32).to_le_bytes()).map_err(ioerr)?;
            dst.write_all(&(comp.len() as u32).to_le_bytes()).map_err(ioerr)?;
            dst.write_all(&comp).map_err(ioerr)?;
            out_len += 8 + comp.len() as u64;
            done += raw.len() as u64;
            progress(done);
        }
    }
    let _ = total; // total only travels in the header
    dst.flush().map_err(ioerr)?;
    Ok(out_len)
}

fn compress_block(b: &[u8], opts: &Opts) -> Result<Vec<u8>, String> {
    core_compress(b, opts).map_err(|e| format!("compress block: {e}"))
}

/// Decode a stream blob from `reader` into `dst`. Returns `(flags, total)` so
/// the caller can tell a folder archive from a plain file. `progress(done)` is
/// called with bytes written so far.
pub fn decompress<R: Read, W: Write>(
    mut reader: R,
    dst: &mut W,
    mut progress: impl FnMut(u64),
) -> Result<(u8, u64), String> {
    let mut magic = [0u8; 6];
    reader.read_exact(&mut magic).map_err(ioerr)?;
    if &magic != MAGIC {
        return Err("not a tessera stream blob".into());
    }
    let mut one = [0u8; 1];
    reader.read_exact(&mut one).map_err(ioerr)?;
    let flags = one[0];
    let mut u64b = [0u8; 8];
    reader.read_exact(&mut u64b).map_err(ioerr)?;
    let total = u64::from_le_bytes(u64b);
    let mut u32b = [0u8; 4];
    reader.read_exact(&mut u32b).map_err(ioerr)?; // block size — informational

    let mut done = 0u64;
    loop {
        // raw_len; clean EOF here = end of stream
        if let Err(e) = reader.read_exact(&mut u32b) {
            if e.kind() == io::ErrorKind::UnexpectedEof {
                break;
            }
            return Err(ioerr(e));
        }
        let _raw_len = u32::from_le_bytes(u32b);
        reader.read_exact(&mut u32b).map_err(ioerr)?;
        let comp_len = u32::from_le_bytes(u32b) as usize;
        let mut comp = vec![0u8; comp_len];
        reader.read_exact(&mut comp).map_err(ioerr)?;

        let bytes = match decompress_any(&comp).map_err(|e| format!("decode block: {e}"))? {
            Decoded::Bytes(b) => b,
            Decoded::Text(s) => s.into_bytes(),
            Decoded::Numeric(_) => return Err("unexpected numeric block in stream".into()),
        };
        dst.write_all(&bytes).map_err(ioerr)?;
        done += bytes.len() as u64;
        progress(done);
    }
    dst.flush().map_err(ioerr)?;
    Ok((flags, total))
}

fn ioerr(e: io::Error) -> String {
    format!("io: {e}")
}

#[cfg(test)]
mod tests {
    use super::*;
    use tessera_core::Level;

    #[test]
    fn roundtrip_multi_block() {
        // ~40 MB across multiple 16 MB blocks; fast level keeps the test quick.
        let mut data = Vec::with_capacity(40 << 20);
        for i in 0..(40u64 << 20) {
            data.push((i.wrapping_mul(2654435761) >> 13) as u8);
        }
        let opts = Opts { level: Level::Fast, ..Opts::default() };

        let mut blob = Vec::new();
        compress(&data[..], data.len() as u64, &mut blob, &opts, true, |_| {}).unwrap();
        assert!(is_stream(&blob));

        let mut out = Vec::new();
        let (flags, total) = decompress(&blob[..], &mut out, |_| {}).unwrap();
        assert_eq!(flags & FLAG_TAR, FLAG_TAR);
        assert_eq!(total, data.len() as u64);
        assert_eq!(out, data);
    }

    #[test]
    fn roundtrip_empty_and_small() {
        let opts = Opts { level: Level::Fast, ..Opts::default() };
        for data in [vec![], vec![7u8; 100], b"hello stream".to_vec()] {
            let mut blob = Vec::new();
            compress(&data[..], data.len() as u64, &mut blob, &opts, false, |_| {}).unwrap();
            let mut out = Vec::new();
            let (flags, _) = decompress(&blob[..], &mut out, |_| {}).unwrap();
            assert_eq!(flags, 0);
            assert_eq!(out, data);
        }
    }
}
