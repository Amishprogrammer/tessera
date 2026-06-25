//! `tessera` — command-line front-end for tessera-core.
//!
//!   tessera c  FILE [-o OUT] [--level fast|max] [--verify]   compress  (MODE_RAW)
//!   tessera d  FILE [-o OUT]                                  decompress
//!   tessera inspect FILE                                      print header
//!
//! With no FILE (or `-`), reads stdin; with `-o -` (or stdin input and no -o),
//! writes stdout. Compression is the universal RAW path (opaque bytes); the
//! numeric fast-path is exposed via the library API, not the file CLI.

use std::io::{self, Read, Write};
use std::path::{Path, PathBuf};
use std::process::ExitCode;

use clap::{Parser, Subcommand, ValueEnum};
use tessera_core::{compress, decompress_any, inspect, Decoded, Level, Opts};

#[derive(Parser)]
#[command(name = "tessera", version, about = "Adaptive ratio-first compression (tessera-core).")]
struct Cli {
    #[command(subcommand)]
    cmd: Cmd,
}

#[derive(Subcommand)]
enum Cmd {
    /// Compress a file (or stdin) -> .tsr
    #[command(visible_alias = "c")]
    Compress {
        /// Input file; omit or use "-" for stdin.
        input: Option<PathBuf>,
        /// Output file; "-" for stdout. Default: <input>.tsr (stdout for stdin).
        #[arg(short, long)]
        output: Option<PathBuf>,
        /// General-path effort.
        #[arg(long, value_enum, default_value_t = LevelArg::Max)]
        level: LevelArg,
        /// After writing, decode the blob and confirm it matches the input.
        #[arg(long)]
        verify: bool,
    },
    /// Decompress a .tsr file (or stdin)
    #[command(visible_alias = "d")]
    Decompress {
        /// Input file; omit or use "-" for stdin.
        input: Option<PathBuf>,
        /// Output file; "-" for stdout. Default: input with .tsr stripped.
        #[arg(short, long)]
        output: Option<PathBuf>,
    },
    /// Print the container header (version, mode, backend, columns)
    Inspect {
        /// Input file; omit or use "-" for stdin.
        input: Option<PathBuf>,
    },
}

#[derive(Copy, Clone, ValueEnum)]
enum LevelArg {
    Fast,
    Max,
}
impl From<LevelArg> for Level {
    fn from(l: LevelArg) -> Self {
        match l {
            LevelArg::Fast => Level::Fast,
            LevelArg::Max => Level::Max,
        }
    }
}

fn is_stdio(p: &Option<PathBuf>) -> bool {
    matches!(p.as_deref().map(Path::to_str), None | Some(Some("-")))
}

fn read_input(p: &Option<PathBuf>) -> io::Result<Vec<u8>> {
    if is_stdio(p) {
        let mut buf = Vec::new();
        io::stdin().lock().read_to_end(&mut buf)?;
        Ok(buf)
    } else {
        std::fs::read(p.as_ref().unwrap())
    }
}

fn write_output(out: &Option<PathBuf>, to_stdout: bool, data: &[u8]) -> io::Result<()> {
    if to_stdout {
        io::stdout().lock().write_all(data)
    } else {
        std::fs::write(out.as_ref().unwrap(), data)
    }
}

fn mode_name(m: u8) -> &'static str {
    match m {
        0 => "RAW",
        1 => "NUMERIC",
        2 => "TEXT",
        _ => "?",
    }
}
fn backend_name(b: u8) -> &'static str {
    match b {
        0 => "none",
        1 => "zlib",
        2 => "lzma",
        3 => "zstd",
        4 => "brotli",
        _ => "?",
    }
}

fn run() -> Result<(), String> {
    let cli = Cli::parse();
    match cli.cmd {
        Cmd::Compress { input, output, level, verify } => {
            let data = read_input(&input).map_err(|e| format!("read input: {e}"))?;
            let opts = Opts { level: level.into(), ..Opts::default() };
            let blob = compress(&data, &opts).map_err(|e| format!("compress: {e}"))?;

            if verify {
                match decompress_any(&blob).map_err(|e| format!("verify decode: {e}"))? {
                    Decoded::Bytes(b) if b == data => {}
                    _ => return Err("verify failed: round-trip did not match input".into()),
                }
            }

            // resolve destination: explicit -o, else <input>.tsr, else stdout
            let (to_stdout, out) = match &output {
                Some(p) if p.as_os_str() == "-" => (true, None),
                Some(p) => (false, Some(p.clone())),
                None if is_stdio(&input) => (true, None),
                None => {
                    let mut p = input.clone().unwrap();
                    let mut name = p.file_name().unwrap().to_os_string();
                    name.push(".tsr");
                    p.set_file_name(name);
                    (false, Some(p))
                }
            };
            write_output(&out, to_stdout, &blob).map_err(|e| format!("write output: {e}"))?;
            if !to_stdout {
                let ratio = if blob.is_empty() { 0.0 } else { data.len() as f64 / blob.len() as f64 };
                eprintln!(
                    "{} bytes -> {} bytes ({:.2}x){}",
                    data.len(),
                    blob.len(),
                    ratio,
                    if verify { " [verified]" } else { "" }
                );
            }
            Ok(())
        }
        Cmd::Decompress { input, output } => {
            let blob = read_input(&input).map_err(|e| format!("read input: {e}"))?;
            let out_bytes = match decompress_any(&blob).map_err(|e| format!("decompress: {e}"))? {
                Decoded::Bytes(b) => b,
                Decoded::Text(s) => s.into_bytes(),
                Decoded::Numeric(_) => {
                    return Err("blob is NUMERIC; not a file-bytes payload (use the library API)".into())
                }
            };
            let (to_stdout, out) = match &output {
                Some(p) if p.as_os_str() == "-" => (true, None),
                Some(p) => (false, Some(p.clone())),
                None if is_stdio(&input) => (true, None),
                None => {
                    let p = input.clone().unwrap();
                    if p.extension().and_then(|e| e.to_str()) == Some("tsr") {
                        (false, Some(p.with_extension("")))
                    } else {
                        // no .tsr suffix to strip: write to stdout to avoid clobbering
                        (true, None)
                    }
                }
            };
            write_output(&out, to_stdout, &out_bytes).map_err(|e| format!("write output: {e}"))?;
            Ok(())
        }
        Cmd::Inspect { input } => {
            let blob = read_input(&input).map_err(|e| format!("read input: {e}"))?;
            let h = inspect(&blob).map_err(|e| format!("inspect: {e}"))?;
            println!("version : {}", h.version);
            println!("mode    : {} ({})", h.mode, mode_name(h.mode));
            println!("backend : {} ({})", h.backend, backend_name(h.backend));
            match h.ncol {
                Some(n) => println!("columns : {n}"),
                None => println!("columns : -"),
            }
            println!("size    : {} bytes", blob.len());
            Ok(())
        }
    }
}

fn main() -> ExitCode {
    match run() {
        Ok(()) => ExitCode::SUCCESS,
        Err(e) => {
            eprintln!("tessera: {e}");
            ExitCode::FAILURE
        }
    }
}
