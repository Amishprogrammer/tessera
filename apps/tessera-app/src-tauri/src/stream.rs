//! Chunked stream container — bounded-RAM compression for arbitrarily large
//! inputs.
//!
//! The single-shot `tessera_core::compress` holds the whole input plus every
//! engine's output in memory, so it does not scale to multi-GB files. This
//! wrapper splits the input into fixed blocks and runs the core codec on each
//! block independently, through a **bounded parallel pipeline**: a reader feeds
//! blocks into a small queue, a pool of workers compresses them, and the writer
//! emits them in order. Two consequences matter for UX:
//!
//!   * peak memory is `~workers * BLOCK`, independent of total size; and
//!   * progress is reported as each block is written — the first tick lands
//!     after a single block, not after a whole wave, so the UI never sits on an
//!     empty bar for tens of seconds.
//!
//! Blocks are compressed at the **fast engine profile** (zstd-19 + zlib),
//! deliberately skipping the slow Brotli-q11 / LZMA-9e passes: on bulk data the
//! ratio is within a couple percent but throughput is ~10x higher, which is the
//! right trade for GB-scale inputs. The single-shot path still honours Max.
//!
//! On-disk layout (little-endian):
//! ```text
//!   magic  "TSRZ1\n"            6 bytes
//!   flags  u8                   bit0 = payload is a tar archive (a folder)
//!   total  u64                  original byte length (for progress + ratio)
//!   block  u32                  uncompressed block size used
//!   repeated until EOF:
//!     comp_len u32              length of the core blob that follows
//!     blob     [comp_len]       a standalone tessera_core RAW/TEXT blob
//! ```

use std::collections::HashMap;
use std::io::{self, Read, Write};
use std::sync::mpsc::sync_channel;
use std::sync::{Arc, Mutex};
use std::thread;

use tessera_core::{compress as core_compress, decompress_any, Decoded, Level, Opts};

pub const MAGIC: &[u8; 6] = b"TSRZ1\n";
pub const FLAG_TAR: u8 = 1;

/// 8 MiB blocks: fine enough for smooth progress, coarse enough that per-block
/// codec overhead and framing stay negligible.
const BLOCK: usize = 8 << 20;
const HEADER_LEN: u64 = (MAGIC.len() + 1 + 8 + 4) as u64;

/// Inputs at or below this size use the single-shot core path (best ratio, can
/// run Max); larger inputs stream.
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

fn ioerr(e: io::Error) -> String {
    format!("io: {e}")
}

/// Compress `reader` (of length `total`) into `dst` through the bounded
/// pipeline, calling `progress(done)` with original bytes consumed after each
/// block is written. `is_tar` records that the payload is a folder archive.
pub fn compress<R: Read + Send, W: Write>(
    reader: R,
    total: u64,
    dst: &mut W,
    opts: &Opts,
    is_tar: bool,
    mut progress: impl FnMut(u64),
) -> Result<u64, String> {
    dst.write_all(MAGIC).map_err(ioerr)?;
    dst.write_all(&[if is_tar { FLAG_TAR } else { 0 }]).map_err(ioerr)?;
    dst.write_all(&total.to_le_bytes()).map_err(ioerr)?;
    dst.write_all(&(BLOCK as u32).to_le_bytes()).map_err(ioerr)?;

    // streaming blocks always use the fast engine profile (see module docs)
    let block_opts = Opts { level: Level::Fast, ..*opts };
    let k = workers();
    let mut out_len = HEADER_LEN;
    let mut done = 0u64;
    let mut err: Option<String> = None;

    thread::scope(|scope| {
        // reader -> workers (bounded: backpressure caps blocks in flight)
        let (in_tx, in_rx) = sync_channel::<(usize, Vec<u8>)>(k);
        let in_rx = Arc::new(Mutex::new(in_rx));
        // workers -> writer
        let (out_tx, out_rx) = sync_channel::<(usize, usize, Result<Vec<u8>, String>)>(k);

        for _ in 0..k {
            let rx = Arc::clone(&in_rx);
            let tx = out_tx.clone();
            let bopts = block_opts;
            scope.spawn(move || loop {
                let item = rx.lock().unwrap().recv();
                match item {
                    Ok((idx, block)) => {
                        let raw = block.len();
                        let r = core_compress(&block, &bopts).map_err(|e| format!("block: {e}"));
                        if tx.send((idx, raw, r)).is_err() {
                            break;
                        }
                    }
                    Err(_) => break, // input closed
                }
            });
        }
        drop(out_tx); // only the worker clones keep the writer alive

        // reader thread
        scope.spawn(move || {
            let mut reader = reader;
            let mut idx = 0usize;
            loop {
                match read_block(&mut reader, BLOCK) {
                    Ok(b) if b.is_empty() => break,
                    Ok(b) => {
                        if in_tx.send((idx, b)).is_err() {
                            break;
                        }
                        idx += 1;
                    }
                    Err(_) => break,
                }
            }
            // in_tx dropped here -> workers drain then exit
        });

        // writer (this thread): reorder by idx, write in order, emit progress
        let mut next = 0usize;
        let mut pending: HashMap<usize, (usize, Result<Vec<u8>, String>)> = HashMap::new();
        while let Ok((idx, raw, res)) = out_rx.recv() {
            pending.insert(idx, (raw, res));
            while let Some((raw, res)) = pending.remove(&next) {
                if err.is_some() {
                    next += 1;
                    continue; // keep draining to unblock workers
                }
                match res {
                    Ok(comp) => {
                        if let Err(e) = dst
                            .write_all(&(comp.len() as u32).to_le_bytes())
                            .and_then(|_| dst.write_all(&comp))
                        {
                            err = Some(ioerr(e));
                        } else {
                            out_len += 4 + comp.len() as u64;
                            done += raw as u64;
                            progress(done);
                        }
                    }
                    Err(e) => err = Some(e),
                }
                next += 1;
            }
        }
    });

    if let Some(e) = err {
        return Err(e);
    }
    let _ = total;
    dst.flush().map_err(ioerr)?;
    Ok(out_len)
}

/// Decode a stream blob from `reader` into `dst`. Returns `(flags, total)`.
/// `progress(done)` is called with bytes written so far. Decode is fast, so it
/// runs sequentially.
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
        if let Err(e) = reader.read_exact(&mut u32b) {
            if e.kind() == io::ErrorKind::UnexpectedEof {
                break;
            }
            return Err(ioerr(e));
        }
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

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn roundtrip_multi_block() {
        // ~40 MB across multiple blocks.
        let mut data = Vec::with_capacity(40 << 20);
        for i in 0..(40u64 << 20) {
            data.push((i.wrapping_mul(2654435761) >> 13) as u8);
        }
        let opts = Opts::default();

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
        let opts = Opts::default();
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
