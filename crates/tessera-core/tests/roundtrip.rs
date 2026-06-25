//! Round-trip correctness: encode then decode in pure Rust must be BIT-EXACT,
//! including -0.0 and NaN (compared via raw bits, not `==`). Ports the spirit of
//! `tests/test_roundtrip.py` and `tests/test_native.py` CASES — the exact float
//! values need not match numpy, only that the round-trip is exact across the
//! encodable backends and both `exhaustive` settings.

use tessera_core::{
    compress_numeric, decompress_numeric, BackendId, Column, Level, Opts,
};

/// Deterministic LCG in [0,1) — stands in for numpy's RNG (values are arbitrary;
/// only bit-exact round-trip matters).
struct Lcg(u64);
impl Lcg {
    fn new(seed: u64) -> Self {
        Lcg(seed.wrapping_mul(0x9E3779B97F4A7C15) | 1)
    }
    fn next_u64(&mut self) -> u64 {
        // xorshift64*
        let mut x = self.0;
        x ^= x >> 12;
        x ^= x << 25;
        x ^= x >> 27;
        self.0 = x;
        x.wrapping_mul(0x2545F4914F6CDD1D)
    }
    fn unit(&mut self) -> f64 {
        // 53-bit mantissa fraction in [0,1)
        (self.next_u64() >> 11) as f64 / (1u64 << 53) as f64
    }
    fn range(&mut self, lo: i64, hi: i64) -> i64 {
        let span = (hi - lo) as u64;
        lo + (self.next_u64() % span) as i64
    }
}

fn col_bytes(c: &Column) -> Vec<u8> {
    match c {
        Column::I64(v) => v.iter().flat_map(|x| x.to_le_bytes()).collect(),
        Column::F64(v) => v.iter().flat_map(|x| x.to_bits().to_le_bytes()).collect(),
    }
}

fn bitexact(a: &Column, b: &Column) {
    match (a, b) {
        (Column::I64(_), Column::I64(_)) | (Column::F64(_), Column::F64(_)) => {}
        _ => panic!("dtype mismatch"),
    }
    assert_eq!(col_bytes(a), col_bytes(b), "bit pattern mismatch");
}

fn cases() -> Vec<(&'static str, Vec<Column>)> {
    let mut rng = Lcg::new(0);
    let counter: Vec<i64> = (0..5000).map(|i| i as i64 * 7 + 1000).collect();
    let regular_ts: Vec<i64> = (0..5000).map(|i| 1_700_000_000 + i as i64 * 60).collect();
    let noisy_sine: Vec<f64> = (0..5000)
        .map(|i| (i as f64 / 50.0).sin() + (rng.unit() - 0.5) * 0.02)
        .collect();
    let sparse: Vec<f64> = (0..5000)
        .map(|_| if rng.unit() < 0.02 { rng.unit() } else { 0.0 })
        .collect();
    let constant: Vec<f64> = vec![3.14; 5000];
    let random: Vec<f64> = (0..5000).map(|_| rng.unit()).collect();
    let neg0_nan: Vec<f64> = vec![0.0, -0.0, f64::NAN, 1.5, -0.0, f64::NAN];
    let tiny: Vec<i64> = vec![42];
    let two_ts: Vec<i64> = (0..3000).map(|i| 1_700_000_000 + i as i64 * 60).collect();
    let two_sine: Vec<f64> = (0..3000).map(|i| (i as f64 / 30.0).sin()).collect();
    // low-cardinality monotonic counter -> should exercise the ANS family
    let mut acc = 0i64;
    let ans_counter: Vec<i64> = (0..50_000)
        .map(|_| {
            acc += rng.range(1, 4);
            acc
        })
        .collect();
    let bounded: Vec<i64> = (0..4000).map(|_| rng.range(0, 1000)).collect();

    vec![
        ("counter", vec![Column::I64(counter)]),
        ("regular_ts", vec![Column::I64(regular_ts)]),
        ("noisy_sine", vec![Column::F64(noisy_sine)]),
        ("sparse", vec![Column::F64(sparse)]),
        ("constant", vec![Column::F64(constant)]),
        ("random", vec![Column::F64(random)]),
        ("with_neg_zero_nan", vec![Column::F64(neg0_nan)]),
        ("tiny", vec![Column::I64(tiny)]),
        (
            "two_col",
            vec![Column::I64(two_ts), Column::F64(two_sine)],
        ),
        ("ans_counter", vec![Column::I64(ans_counter)]),
        ("bounded_ints", vec![Column::I64(bounded)]),
    ]
}

fn backends() -> Vec<BackendId> {
    // backends whose ENCODE is available in this build (the numeric A/B backend).
    let mut v = vec![
        BackendId::NONE,
        BackendId::ZLIB,
        BackendId::LZMA,
        BackendId::BROTLI,
    ];
    if cfg!(feature = "native-codecs") {
        v.push(BackendId::ZSTD);
    }
    v
}

#[test]
fn roundtrip_all_cases_all_backends() {
    for (name, cols) in cases() {
        for &backend in &backends() {
            for &exhaustive in &[true, false] {
                for &level in &[Level::Max, Level::Fast] {
                    let opts = Opts {
                        level,
                        backend,
                        exhaustive,
                        ..Opts::default()
                    };
                    let blob = compress_numeric(&cols, &opts)
                        .unwrap_or_else(|e| panic!("{name} enc {backend:?} ex={exhaustive}: {e}"));
                    let out = decompress_numeric(&blob)
                        .unwrap_or_else(|e| panic!("{name} dec {backend:?}: {e}"));
                    assert_eq!(out.len(), cols.len(), "{name}: ncol");
                    for (a, b) in cols.iter().zip(&out) {
                        bitexact(a, b);
                    }
                }
            }
        }
    }
}

#[test]
fn empty_int_column() {
    let cols = vec![Column::I64(vec![])];
    let blob = compress_numeric(&cols, &Opts::default()).unwrap();
    let out = decompress_numeric(&blob).unwrap();
    assert_eq!(out.len(), 1);
    match &out[0] {
        Column::I64(v) => assert!(v.is_empty()),
        _ => panic!("expected empty i64"),
    }
}

#[test]
fn empty_float_column() {
    let cols = vec![Column::F64(vec![])];
    let blob = compress_numeric(&cols, &Opts::default()).unwrap();
    let out = decompress_numeric(&blob).unwrap();
    match &out[0] {
        Column::F64(v) => assert!(v.is_empty()),
        _ => panic!("expected empty f64"),
    }
}

#[test]
fn neg_zero_and_nan_bit_exact() {
    // -0.0 and NaN must survive bit-for-bit (the float<->sortable map is pure
    // bit ops). Compare bits explicitly.
    let cols = vec![Column::F64(vec![0.0, -0.0, f64::NAN, -f64::NAN, 1.5])];
    let blob = compress_numeric(&cols, &Opts::default()).unwrap();
    let out = decompress_numeric(&blob).unwrap();
    if let (Column::F64(a), Column::F64(b)) = (&cols[0], &out[0]) {
        for (x, y) in a.iter().zip(b) {
            assert_eq!(x.to_bits(), y.to_bits(), "float bit mismatch");
        }
    } else {
        panic!("expected f64 cols");
    }
}

#[test]
fn unequal_columns_rejected() {
    let cols = vec![Column::I64(vec![1, 2, 3]), Column::I64(vec![1, 2])];
    assert!(compress_numeric(&cols, &Opts::default()).is_err());
}

#[test]
fn text_and_bytes_roundtrip() {
    use tessera_core::{
        compress, compress_str, decompress, decompress_str, inspect,
    };
    let opts = Opts::default();
    let b = b"arbitrary bytes \x00\x01\x02 and more and more and more".repeat(20);
    let blob = compress(&b, &opts).unwrap();
    assert_eq!(decompress(&blob).unwrap(), b);
    assert_eq!(inspect(&blob).unwrap().mode, 0);

    let s = "some text — with unicode 你好 ".repeat(20);
    let tblob = compress_str(&s, &opts).unwrap();
    assert_eq!(decompress_str(&tblob).unwrap(), s);
    assert_eq!(inspect(&tblob).unwrap().mode, 2);

    // never inflate: tiny incompressible input stores raw (mode RAW, backend none)
    let tiny = compress(b"x", &opts).unwrap();
    assert_eq!(decompress(&tiny).unwrap(), b"x");
}
