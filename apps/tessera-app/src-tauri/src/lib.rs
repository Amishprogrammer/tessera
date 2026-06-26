//! Tessera desktop — Tauri 2 backend.
//!
//! Thin command layer over `tessera-core`. The frontend hands us a filesystem
//! **path** (from the OS drag-drop event or the native file dialog); bytes never
//! cross the JS bridge.
//!
//! Small inputs use the single-shot core codec (best ratio). Large inputs (and
//! large folders) use the chunked [`stream`] container: bounded RAM regardless
//! of size, parallel across cores, with per-chunk progress emitted to the UI.

mod stream;

use std::io::{Read, Write};
use std::path::{Path, PathBuf};

use serde::Serialize;
use tauri::{AppHandle, Emitter};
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

/// Progress tick emitted on the `op-progress` event, keyed by the UI's op id.
#[derive(Serialize, Clone)]
struct Progress {
    id: String,
    phase: String,
    done: u64,
    /// 0 when unknown (the UI then shows an indeterminate bar).
    total: u64,
}

fn emit(app: &AppHandle, id: &str, phase: &str, done: u64, total: u64) {
    let _ = app.emit("op-progress", Progress { id: id.into(), phase: phase.into(), done, total });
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

/// A temp file removed when this guard drops (best-effort cleanup).
struct TempFile(PathBuf);
impl Drop for TempFile {
    fn drop(&mut self) {
        let _ = std::fs::remove_file(&self.0);
    }
}

/// A `Write` that reports the running byte count to a callback (throttled by
/// the caller). Used to surface tar/bundle progress.
struct CountWriter<W: Write, F: FnMut(u64)> {
    inner: W,
    total: u64,
    cb: F,
}
impl<W: Write, F: FnMut(u64)> Write for CountWriter<W, F> {
    fn write(&mut self, buf: &[u8]) -> std::io::Result<usize> {
        let n = self.inner.write(buf)?;
        self.total += n as u64;
        (self.cb)(self.total);
        Ok(n)
    }
    fn flush(&mut self) -> std::io::Result<()> {
        self.inner.flush()
    }
}

/// A POSIX (`ustar`) tar header carries the magic "ustar" at byte offset 257.
fn is_tar(b: &[u8]) -> bool {
    b.len() >= 263 && &b[257..262] == b"ustar"
}

/// Recursive byte size of a directory's regular files (for progress totals).
fn dir_size(p: &Path) -> u64 {
    let mut total = 0;
    if let Ok(rd) = std::fs::read_dir(p) {
        for e in rd.flatten() {
            let path = e.path();
            match e.file_type() {
                Ok(t) if t.is_dir() => total += dir_size(&path),
                Ok(t) if t.is_file() => total += e.metadata().map(|m| m.len()).unwrap_or(0),
                _ => {}
            }
        }
    }
    total
}

/// Stream a directory tree into `dst` as a tar archive, emitting "bundling"
/// progress. The folder's own name is the archive root (extraction recreates
/// `Foo/...`).
fn tar_dir_to(src: &Path, dst: impl Write, app: &AppHandle, id: &str, total: u64) -> Result<(), String> {
    let root = src.file_name().ok_or("folder has no name")?;
    let mut last = 0u64;
    let counting = CountWriter {
        inner: dst,
        total: 0,
        cb: |n| {
            if n - last >= (8 << 20) {
                last = n;
                emit(app, id, "bundling", n, total);
            }
        },
    };
    let mut builder = tar::Builder::new(counting);
    builder.append_dir_all(root, src).map_err(|e| format!("tar folder: {e}"))?;
    builder.finish().map_err(|e| format!("tar finalize: {e}"))?;
    Ok(())
}

/// Extract a tar stream into a fresh, non-clobbering directory. The archive's
/// leading path component is stripped and replaced by `dest`, and any `..`
/// entry is rejected, so nothing outside `dest` is ever written.
fn untar_to(reader: impl Read, dest: &Path) -> Result<(), String> {
    std::fs::create_dir_all(dest).map_err(|e| format!("mkdir: {e}"))?;
    let mut ar = tar::Archive::new(reader);
    for entry in ar.entries().map_err(|e| format!("read archive: {e}"))? {
        let mut e = entry.map_err(|e| format!("read entry: {e}"))?;
        let path = e.path().map_err(|e| format!("entry path: {e}"))?.into_owned();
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

fn opts_for(level: &str) -> Opts {
    Opts {
        level: if level == "fast" { Level::Fast } else { Level::Max },
        ..Opts::default()
    }
}

/// Compress a temp tar (or a large plain file) via the chunked stream codec,
/// writing to `dst`. Returns (in_len, out_len).
fn stream_compress_file(
    src: &Path,
    dst: &Path,
    opts: &Opts,
    is_tar_payload: bool,
    app: &AppHandle,
    id: &str,
) -> Result<(u64, u64), String> {
    let in_len = std::fs::metadata(src).map_err(|e| format!("stat: {e}"))?.len();
    let reader = std::io::BufReader::new(std::fs::File::open(src).map_err(|e| format!("open: {e}"))?);
    let mut writer = std::io::BufWriter::new(std::fs::File::create(dst).map_err(|e| format!("create: {e}"))?);

    let mut last = 0u64;
    let out_len = stream::compress(reader, in_len, &mut writer, opts, is_tar_payload, |done| {
        if done - last >= (16 << 20) || done == in_len {
            last = done;
            emit(app, id, "compressing", done, in_len);
        }
    })?;
    writer.flush().map_err(|e| format!("flush: {e}"))?;
    Ok((in_len, out_len))
}

#[tauri::command]
fn compress_path(app: AppHandle, input: String, level: String, op_id: String) -> Result<OpResult, String> {
    let src = PathBuf::from(&input);
    let opts = opts_for(&level);

    // ---- folder ----------------------------------------------------------
    if src.is_dir() {
        let root = src.file_name().unwrap().to_string_lossy().into_owned();
        let dst = non_clobbering(src.with_file_name(format!("{root}.tar.tsr")));
        let folder_bytes = dir_size(&src);

        // tar to a temp file (bounded RAM) so we can size it and stream it.
        let tmp = TempFile(std::env::temp_dir().join(format!("tessera-{op_id}.tar")));
        emit(&app, &op_id, "bundling", 0, folder_bytes);
        {
            let f = std::fs::File::create(&tmp.0).map_err(|e| format!("temp create: {e}"))?;
            tar_dir_to(&src, std::io::BufWriter::new(f), &app, &op_id, folder_bytes)?;
        }
        let tar_len = std::fs::metadata(&tmp.0).map_err(|e| format!("stat: {e}"))?.len();

        let (in_len, out_len, mode, backend) = if tar_len <= stream::STREAM_THRESHOLD {
            // small folder: single-shot for best ratio
            let bundle = std::fs::read(&tmp.0).map_err(|e| format!("read temp: {e}"))?;
            emit(&app, &op_id, "compressing", 0, tar_len);
            let blob = compress(&bundle, &opts).map_err(|e| format!("compress: {e}"))?;
            std::fs::write(&dst, &blob).map_err(|e| format!("write: {e}"))?;
            emit(&app, &op_id, "compressing", tar_len, tar_len);
            let h = inspect(&blob).map_err(|e| format!("inspect: {e}"))?;
            (bundle.len() as u64, blob.len() as u64, mode_name(h.mode), backend_name(h.backend))
        } else {
            let (i, o) = stream_compress_file(&tmp.0, &dst, &opts, true, &app, &op_id)?;
            (i, o, "stream".into(), "best-of".into())
        };

        return Ok(OpResult {
            input_path: input,
            output_path: dst.to_string_lossy().into_owned(),
            in_len,
            out_len,
            ratio: if out_len == 0 { 0.0 } else { in_len as f64 / out_len as f64 },
            mode: format!("{mode} (folder)"),
            backend,
        });
    }

    // ---- file ------------------------------------------------------------
    if !src.is_file() {
        return Err(format!("not a file or folder: {input}"));
    }
    let mut name = src.file_name().ok_or("input has no file name")?.to_os_string();
    name.push(".tsr");
    let dst = non_clobbering(src.with_file_name(name));
    let file_len = std::fs::metadata(&src).map_err(|e| format!("stat: {e}"))?.len();

    if file_len <= stream::STREAM_THRESHOLD {
        emit(&app, &op_id, "compressing", 0, file_len);
        let stats = compress_file(&src, &dst, &opts).map_err(|e| format!("compress: {e}"))?;
        emit(&app, &op_id, "compressing", file_len, file_len);
        return Ok(OpResult {
            input_path: input,
            output_path: dst.to_string_lossy().into_owned(),
            in_len: stats.in_len,
            out_len: stats.out_len,
            ratio: stats.ratio,
            mode: mode_name(stats.mode),
            backend: backend_name(stats.backend),
        });
    }

    let (in_len, out_len) = stream_compress_file(&src, &dst, &opts, false, &app, &op_id)?;
    Ok(OpResult {
        input_path: input,
        output_path: dst.to_string_lossy().into_owned(),
        in_len,
        out_len,
        ratio: if out_len == 0 { 0.0 } else { in_len as f64 / out_len as f64 },
        mode: "stream".into(),
        backend: "best-of".into(),
    })
}

#[tauri::command]
fn decompress_path(app: AppHandle, input: String, op_id: String) -> Result<OpResult, String> {
    let src = PathBuf::from(&input);
    if !src.is_file() {
        return Err(format!("not a file: {input}"));
    }

    // peek the magic to route stream vs single-shot
    let mut head = [0u8; 6];
    let n = {
        let mut f = std::fs::File::open(&src).map_err(|e| format!("open: {e}"))?;
        f.read(&mut head).map_err(|e| format!("read: {e}"))?
    };

    // ---- chunked stream blob --------------------------------------------
    if stream::is_stream(&head[..n]) {
        let reader = std::io::BufReader::new(std::fs::File::open(&src).map_err(|e| format!("open: {e}"))?);

        // peek the flags byte to know whether the payload is a folder archive
        let is_folder = n >= 1 && {
            let mut fb = [0u8; 7];
            let mut f = std::fs::File::open(&src).map_err(|e| format!("open: {e}"))?;
            f.read_exact(&mut fb).map_err(|e| format!("read: {e}"))?;
            fb[6] & stream::FLAG_TAR != 0
        };

        if is_folder {
            // decode to a temp tar, then extract into a folder
            let tmp = TempFile(std::env::temp_dir().join(format!("tessera-{op_id}.untar")));
            let (in_len, out_len, total) = {
                let mut w = std::io::BufWriter::new(std::fs::File::create(&tmp.0).map_err(|e| format!("temp: {e}"))?);
                let mut last = 0u64;
                let blob_len = std::fs::metadata(&src).map_err(|e| format!("stat: {e}"))?.len();
                let (_flags, total) = stream::decompress(reader, &mut w, |done| {
                    if done - last >= (16 << 20) {
                        last = done;
                        emit(&app, &op_id, "decompressing", done, 0);
                    }
                })?;
                w.flush().map_err(|e| format!("flush: {e}"))?;
                let out_len = std::fs::metadata(&tmp.0).map_err(|e| format!("stat: {e}"))?.len();
                (blob_len, out_len, total)
            };
            let stem = src.file_stem().and_then(|s| s.to_str()).unwrap_or("restored");
            let stem = stem.strip_suffix(".tar").unwrap_or(stem);
            let dest = non_clobbering(src.with_file_name(stem));
            emit(&app, &op_id, "extracting", 0, total);
            let tf = std::io::BufReader::new(std::fs::File::open(&tmp.0).map_err(|e| format!("open: {e}"))?);
            untar_to(tf, &dest)?;
            return Ok(OpResult {
                input_path: input,
                output_path: dest.to_string_lossy().into_owned(),
                in_len,
                out_len,
                ratio: if in_len == 0 { 0.0 } else { out_len as f64 / in_len as f64 },
                mode: "stream (folder)".into(),
                backend: "best-of".into(),
            });
        }

        // plain large file: strip .tsr (or append .out)
        let dst = if src.extension().and_then(|e| e.to_str()) == Some("tsr") {
            src.with_extension("")
        } else {
            let mut nm = src.file_name().unwrap().to_os_string();
            nm.push(".out");
            src.with_file_name(nm)
        };
        let dst = non_clobbering(dst);
        let in_len = std::fs::metadata(&src).map_err(|e| format!("stat: {e}"))?.len();
        let mut w = std::io::BufWriter::new(std::fs::File::create(&dst).map_err(|e| format!("create: {e}"))?);
        let mut last = 0u64;
        let (_flags, _total) = stream::decompress(reader, &mut w, |done| {
            if done - last >= (16 << 20) {
                last = done;
                emit(&app, &op_id, "decompressing", done, 0);
            }
        })?;
        w.flush().map_err(|e| format!("flush: {e}"))?;
        let out_len = std::fs::metadata(&dst).map_err(|e| format!("stat: {e}"))?.len();
        return Ok(OpResult {
            input_path: input,
            output_path: dst.to_string_lossy().into_owned(),
            in_len,
            out_len,
            ratio: if in_len == 0 { 0.0 } else { out_len as f64 / in_len as f64 },
            mode: "stream".into(),
            backend: "best-of".into(),
        });
    }

    // ---- single-shot core blob ------------------------------------------
    let blob = std::fs::read(&src).map_err(|e| format!("read: {e}"))?;
    let out_bytes = match decompress_any(&blob).map_err(|e| format!("decompress: {e}"))? {
        Decoded::Bytes(b) => b,
        Decoded::Text(s) => s.into_bytes(),
        Decoded::Numeric(_) => return Err("blob is NUMERIC, not a file/folder payload".into()),
    };
    let h = inspect(&blob).map_err(|e| format!("inspect: {e}"))?;

    if is_tar(&out_bytes) {
        let stem = src.file_stem().and_then(|s| s.to_str()).unwrap_or("restored");
        let stem = stem.strip_suffix(".tar").unwrap_or(stem);
        let dest = non_clobbering(src.with_file_name(stem));
        untar_to(&out_bytes[..], &dest)?;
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

    let dst = if src.extension().and_then(|e| e.to_str()) == Some("tsr") {
        src.with_extension("")
    } else {
        let mut nm = src.file_name().unwrap().to_os_string();
        nm.push(".out");
        src.with_file_name(nm)
    };
    let dst = non_clobbering(dst);
    let stats = decompress_file(&src, &dst).map_err(|e| format!("decompress: {e}"))?;
    Ok(OpResult {
        input_path: input,
        output_path: dst.to_string_lossy().into_owned(),
        in_len: stats.in_len,
        out_len: stats.out_len,
        ratio: if stats.in_len == 0 { 0.0 } else { stats.out_len as f64 / stats.in_len as f64 },
        mode: mode_name(stats.mode),
        backend: backend_name(stats.backend),
    })
}

#[tauri::command]
fn inspect_path(input: String) -> Result<InspectResult, String> {
    let mut head = [0u8; 6];
    let n = {
        let mut f = std::fs::File::open(&input).map_err(|e| format!("open: {e}"))?;
        f.read(&mut head).map_err(|e| format!("read: {e}"))?
    };
    let size = std::fs::metadata(&input).map_err(|e| format!("stat: {e}"))?.len();
    if stream::is_stream(&head[..n]) {
        return Ok(InspectResult {
            version: 1,
            mode: "stream".into(),
            backend: "best-of".into(),
            columns: None,
            size,
        });
    }
    let blob = std::fs::read(&input).map_err(|e| format!("read: {e}"))?;
    let h = inspect(&blob).map_err(|e| format!("inspect: {e}"))?;
    Ok(InspectResult {
        version: h.version,
        mode: mode_name(h.mode),
        backend: backend_name(h.backend),
        columns: h.ncol,
        size,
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
