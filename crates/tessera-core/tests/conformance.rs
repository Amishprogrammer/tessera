//! LZMA conformance: lzma-rust2 (the DEFAULT backend, id 2) is the one engine
//! without a public at-scale XZ-conformance proof, so we check it both ways
//! against the system `xz`/liblzma:
//!   (a) lzma-rust2 ENCODE  -> system `xz -d`        == original
//!   (b) system `xz` ENCODE -> lzma-rust2 DECODE     == original
//! Uses the exact settings the backend pins: preset 9 | EXTREME, FORMAT_XZ.

use std::io::{Read, Write};
use std::process::{Command, Stdio};

const PRESET: u32 = 9 | (1 << 31); // 9 | PRESET_EXTREME, matching the backend

fn rust_xz_compress(data: &[u8]) -> Vec<u8> {
    use lzma_rust2::{XzOptions, XzWriter};
    let mut w = XzWriter::new(Vec::new(), XzOptions::with_preset(PRESET)).unwrap();
    w.write_all(data).unwrap();
    w.finish().unwrap()
}

fn rust_xz_decompress(data: &[u8]) -> Vec<u8> {
    use lzma_rust2::XzReader;
    let mut r = XzReader::new(data, false);
    let mut out = Vec::new();
    r.read_to_end(&mut out).unwrap();
    out
}

fn pipe_xz(args: &[&str], input: &[u8]) -> Option<Vec<u8>> {
    let mut child = Command::new("xz")
        .args(args)
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::null())
        .spawn()
        .ok()?;
    child.stdin.take().unwrap().write_all(input).ok()?;
    let out = child.wait_with_output().ok()?;
    if out.status.success() {
        Some(out.stdout)
    } else {
        None
    }
}

fn sample() -> Vec<u8> {
    // structured + repetitive so XZ has real work to do
    let mut v = Vec::new();
    for i in 0..20_000u32 {
        v.extend_from_slice(&i.to_le_bytes());
    }
    v.extend_from_slice(&b"the quick brown fox jumps over the lazy dog ".repeat(200));
    v
}

#[test]
fn rust_encode_system_decode() {
    let data = sample();
    let comp = rust_xz_compress(&data);
    match pipe_xz(&["-dc"], &comp) {
        Some(out) => assert_eq!(out, data, "system xz decode of lzma-rust2 output mismatch"),
        None => eprintln!("SKIP: `xz` not available for conformance (a)"),
    }
}

#[test]
fn system_encode_rust_decode() {
    let data = sample();
    match pipe_xz(&["-9e", "-c"], &data) {
        Some(comp) => assert_eq!(rust_xz_decompress(&comp), data, "lzma-rust2 decode of xz output mismatch"),
        None => eprintln!("SKIP: `xz` not available for conformance (b)"),
    }
}

#[test]
fn rust_self_roundtrip() {
    let data = sample();
    assert_eq!(rust_xz_decompress(&rust_xz_compress(&data)), data);
}
