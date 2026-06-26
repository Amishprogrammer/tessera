//! Tessera desktop — Tauri 2 backend.
//!
//! Thin command layer over `tessera-core`'s file API. The frontend hands us a
//! filesystem **path** (from the OS drag-drop event or the native file dialog);
//! bytes never cross the JS bridge. Each command picks a non-clobbering output
//! path, runs the codec, and returns stats for the UI.

use std::path::{Path, PathBuf};

use serde::Serialize;
use tessera_core::{compress_file, decompress_file, inspect, Level, Opts};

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

#[tauri::command]
fn compress_path(input: String, level: String) -> Result<OpResult, String> {
    let src = PathBuf::from(&input);
    if !src.is_file() {
        return Err(format!("not a file: {input}"));
    }
    let opts = Opts {
        level: if level == "fast" { Level::Fast } else { Level::Max },
        ..Opts::default()
    };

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
