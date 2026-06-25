//! End-to-end CLI test: `tessera c FILE && tessera d FILE.tsr && cmp`, plus
//! stdin/stdout piping and `inspect`.

use std::fs;
use std::process::{Command, Stdio};

fn bin() -> &'static str {
    env!("CARGO_BIN_EXE_tessera")
}

fn tmpdir(tag: &str) -> std::path::PathBuf {
    // unique per (pid, test, monotonic counter) so parallel tests never collide
    use std::sync::atomic::{AtomicU64, Ordering};
    static N: AtomicU64 = AtomicU64::new(0);
    let mut p = std::env::temp_dir();
    p.push(format!(
        "tessera-cli-{}-{}-{}",
        std::process::id(),
        tag,
        N.fetch_add(1, Ordering::Relaxed)
    ));
    let _ = fs::create_dir_all(&p);
    p
}

#[test]
fn compress_decompress_cmp() {
    let dir = tmpdir("cmp");
    let input = dir.join("in.bin");
    let blob = dir.join("in.bin.tsr");
    let out = dir.join("out.bin");

    // compressible payload
    let mut data = Vec::new();
    for _ in 0..500 {
        data.extend_from_slice(b"tessera cli round-trip payload ");
    }
    fs::write(&input, &data).unwrap();

    // compress with verify-on-write
    let st = Command::new(bin())
        .args(["c", input.to_str().unwrap(), "--verify"])
        .status()
        .unwrap();
    assert!(st.success(), "compress failed");
    assert!(blob.exists(), ".tsr not written");

    // decompress
    let st = Command::new(bin())
        .args(["d", blob.to_str().unwrap(), "-o", out.to_str().unwrap()])
        .status()
        .unwrap();
    assert!(st.success(), "decompress failed");

    // cmp
    assert_eq!(fs::read(&out).unwrap(), data, "round-trip mismatch");

    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn stdin_stdout_pipe() {
    let payload = b"piping data through tessera ".repeat(40);

    // compress via stdin -> stdout
    let mut c = Command::new(bin())
        .arg("c")
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .spawn()
        .unwrap();
    use std::io::Write;
    c.stdin.take().unwrap().write_all(&payload).unwrap();
    let blob = c.wait_with_output().unwrap().stdout;
    assert!(!blob.is_empty());

    // decompress via stdin -> stdout
    let mut d = Command::new(bin())
        .arg("d")
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .spawn()
        .unwrap();
    d.stdin.take().unwrap().write_all(&blob).unwrap();
    let out = d.wait_with_output().unwrap().stdout;
    assert_eq!(out, payload);
}

#[test]
fn inspect_reports_header() {
    let dir = tmpdir("inspect");
    let input = dir.join("hello.txt");
    fs::write(&input, b"hello hello hello hello hello hello").unwrap();
    Command::new(bin())
        .args(["c", input.to_str().unwrap()])
        .status()
        .unwrap();
    let out = Command::new(bin())
        .args(["inspect", dir.join("hello.txt.tsr").to_str().unwrap()])
        .output()
        .unwrap();
    assert!(out.status.success());
    let s = String::from_utf8(out.stdout).unwrap();
    assert!(s.contains("version : 3"), "missing version: {s}");
    assert!(s.contains("RAW"), "missing mode: {s}");
    let _ = fs::remove_dir_all(&dir);
}
