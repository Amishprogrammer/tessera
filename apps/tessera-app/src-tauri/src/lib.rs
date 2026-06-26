//! Tessera desktop — Tauri 2 backend.
//!
//! Thin command layer over `tessera-core`'s file API. The frontend hands us a
//! filesystem **path** (from the OS drag-drop event or the native file dialog);
//! bytes never cross the JS bridge. Each command picks a non-clobbering output
//! path, runs the codec, and returns stats for the UI.

use std::path::{Path, PathBuf};

use serde::Serialize;
use tessera_core::{compress, compress_file, decompress_any, decompress_file, inspect, Decoded, Level, Opts};

/// Result of a compress or decompress run, surfaced to the UI.
#[derive(Serialize)]
struct OpResult {
    input_path: String,
    output_path: String,
    in_len: u64,
    out_len: u64,
    /// in_len / out_len for compress; out_len / in_len for decompress (both "how
    /// much bigger the original is than the blob").
    ratio: f64,
    mode: String,
    backend: String,
}

/// Header fields for the inspect panel.
#[derive(Serialize)]
struct InspectResult {
    version: u8,
    mode: String,
    backend: String,
    columns: Option<u8>,
    size: u64,
}

fn mode_name(m: u8) -> String {
    match m {
        0 => "raw",
        1 => "numeric",
        2 => "text",
        _ => "?",
    }
    .into()
}

fn backend_name(b: u8) -> String {
    match b {
        0 => "none",
        1 => "zlib",
        2 => "lzma",
        3 => "zstd",
        4 => "brotli",
        _ => "?",
    }
    .into()
}

/// Return `base` if free, else `base (1)`, `base (2)`, ... keeping any extension.
fn non_clobbering(base: PathBuf) -> PathBuf {
    if !base.exists() {
        return base;
    }
    let parent = base.parent().map(Path::to_path_buf).unwrap_or_default();
    let stem = base.file_stem().and_then(|s| s.to_str()).unwrap_or("out").to_string();
    let ext = base.extension().and_then(|e| e.to_str()).map(|e| format!(".{e}")).unwrap_or_default();
    for n in 1..10_000 {
        let cand = parent.join(format!("{stem} ({n}){ext}"));
        if !cand.exists() {
            return cand;
        }
    }
    base
}

/// A POSIX (`ustar`) tar header carries the magic "ustar" at byte offset 257.
/// We use it to recognise a folder archive on the decompress path.
fn is_tar(b: &[u8]) -> bool {
    b.len() >= 263 && &b[257..262] == b"ustar"
}

/// Pack a directory tree into a single in-memory tar stream. The folder's own
/// name is the archive root, so extraction recreates `Foo/...`.
fn tar_dir(src: &Path) -> Result<Vec<u8>, String> {
    let root = src.file_name().ok_or("folder has no name")?;
    let mut builder = tar::Builder::new(Vec::new());
    builder
        .append_dir_all(root, src)
        .map_err(|e| format!("tar folder: {e}"))?;
    builder.into_inner().map_err(|e| format!("tar finalize: {e}"))
}

/// Extract a tar stream into a fresh, non-clobbering directory. The archive's
/// leading path component (the original folder name) is stripped and replaced
/// by `dest`, so nothing outside `dest` is ever written.
fn untar_to(bytes: &[u8], dest: &Path) -> Result<(), String> {
    std::fs::create_dir_all(dest).map_err(|e| format!("mkdir: {e}"))?;
    let mut ar = tar::Archive::new(bytes);
    for entry in ar.entries().map_err(|e| format!("read archive: {e}"))? {
        let mut e = entry.map_err(|e| format!("read entry: {e}"))?;
        let path = e.path().map_err(|e| format!("entry path: {e}"))?.into_owned();
        // drop the archive-root component; reject any `..` escape.
        let rel: PathBuf = path.components().skip(1).collect();
        if rel.as_os_str().is_empty()
            || rel.components().any(|c| matches!(c, std::path::Component::ParentDir))
        {
            continue;
        }
        let out = dest.join(rel);
        if let Some(parent) = out.parent() {
            std::fs::create_dir_all(parent).map_err(|e| format!("mkdir: {e}"))?;
        }
        e.unpack(&out).map_err(|e| format!("unpack: {e}"))?;
    }
    Ok(())
}

#[tauri::command]
fn compress_path(input: String, level: String) -> Result<OpResult, String> {
    let src = PathBuf::from(&input);
    let opts = Opts {
        level: if level == "fast" { Level::Fast } else { Level::Max },
        ..Opts::default()
    };

    if src.is_dir() {
        // folder → tar → tessera → <folder>.tar.tsr
        let bundle = tar_dir(&src)?;
        let blob = compress(&bundle, &opts).map_err(|e| format!("compress: {e}"))?;
        let root = src.file_name().unwrap().to_string_lossy();
        let dst = non_clobbering(src.with_file_name(format!("{root}.tar.tsr")));
        std::fs::write(&dst, &blob).map_err(|e| format!("write: {e}"))?;
        let h = inspect(&blob).map_err(|e| format!("inspect: {e}"))?;
        return Ok(OpResult {
            input_path: input,
            output_path: dst.to_string_lossy().into_owned(),
            in_len: bundle.len() as u64,
            out_len: blob.len() as u64,
            ratio: if blob.is_empty() { 0.0 } else { bundle.len() as f64 / blob.len() as f64 },
            mode: mode_name(h.mode),
            backend: backend_name(h.backend),
        });
    }

    if !src.is_file() {
        return Err(format!("not a file or folder: {input}"));
    }

    // <input>.tsr next to the source.
    let mut name = src.file_name().ok_or("input has no file name")?.to_os_string();
    name.push(".tsr");
    let dst = non_clobbering(src.with_file_name(name));

    let stats = compress_file(&src, &dst, &opts).map_err(|e| format!("compress: {e}"))?;
    Ok(OpResult {
        input_path: input,
        output_path: dst.to_string_lossy().into_owned(),
        in_len: stats.in_len,
        out_len: stats.out_len,
        ratio: stats.ratio,
        mode: mode_name(stats.mode),
        backend: backend_name(stats.backend),
    })
}

#[tauri::command]
fn decompress_path(input: String) -> Result<OpResult, String> {
    let src = PathBuf::from(&input);
    if !src.is_file() {
        return Err(format!("not a file: {input}"));
    }

    let blob = std::fs::read(&src).map_err(|e| format!("read: {e}"))?;
    let out_bytes = match decompress_any(&blob).map_err(|e| format!("decompress: {e}"))? {
        Decoded::Bytes(b) => b,
        Decoded::Text(s) => s.into_bytes(),
        Decoded::Numeric(_) => return Err("blob is NUMERIC, not a file/folder payload".into()),
    };
    let h = inspect(&blob).map_err(|e| format!("inspect: {e}"))?;

    // a folder archive decodes to a tar stream → extract back into a folder.
    if is_tar(&out_bytes) {
        // strip .tsr then .tar to recover the folder name.
        let stem = src.file_stem().and_then(|s| s.to_str()).unwrap_or("restored");
        let stem = stem.strip_suffix(".tar").unwrap_or(stem);
        let dest = non_clobbering(src.with_file_name(stem));
        untar_to(&out_bytes, &dest)?;
        return Ok(OpResult {
            input_path: input,
            output_path: dest.to_string_lossy().into_owned(),
            in_len: blob.len() as u64,
            out_len: out_bytes.len() as u64,
            ratio: if blob.is_empty() { 0.0 } else { out_bytes.len() as f64 / blob.len() as f64 },
            mode: format!("{} (folder)", mode_name(h.mode)),
            backend: backend_name(h.backend),
        });
    }

    // strip a trailing .tsr; otherwise append .out so we never overwrite the blob.
    let dst = if src.extension().and_then(|e| e.to_str()) == Some("tsr") {
        src.with_extension("")
    } else {
        let mut n = src.file_name().unwrap().to_os_string();
        n.push(".out");
        src.with_file_name(n)
    };
    let dst = non_clobbering(dst);

    let stats = decompress_file(&src, &dst).map_err(|e| format!("decompress: {e}"))?;
    Ok(OpResult {
        input_path: input,
        output_path: dst.to_string_lossy().into_owned(),
        in_len: stats.in_len,
        out_len: stats.out_len,
        // for decode, report how much the original expands vs the blob.
        ratio: if stats.in_len == 0 { 0.0 } else { stats.out_len as f64 / stats.in_len as f64 },
        mode: mode_name(stats.mode),
        backend: backend_name(stats.backend),
    })
}

#[tauri::command]
fn inspect_path(input: String) -> Result<InspectResult, String> {
    let blob = std::fs::read(&input).map_err(|e| format!("read: {e}"))?;
    let h = inspect(&blob).map_err(|e| format!("inspect: {e}"))?;
    Ok(InspectResult {
        version: h.version,
        mode: mode_name(h.mode),
        backend: backend_name(h.backend),
        columns: h.ncol,
        size: blob.len() as u64,
    })
}

#[cfg_attr(mobile, tauri::mobile_entry_point)]
pub fn run() {
    tauri::Builder::default()
        .plugin(tauri_plugin_dialog::init())
        .invoke_handler(tauri::generate_handler![
            compress_path,
            decompress_path,
            inspect_path
        ])
        .run(tauri::generate_context!())
        .expect("error while running tessera app");
}
