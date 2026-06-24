# Compression Ratio: State of the Art & Opportunities

**Scope:** Lossless compression *and* sharing/transfer, optimized for **compression ratio**, across (1) telemetry/time-series/observability data and (2) media. Non-AI systems/algorithms only.

**Method:** Deep-research harness — 5 search angles, 24 sources fetched, 117 falsifiable claims extracted, top 25 verified by 3-vote adversarial review (a claim needed 2/3 to be killed). 23 survived.

> **Coverage honesty:** Verification budget capped at the top 25 claims, and **all 23 survivors landed in time-series/telemetry compression.** Media and transfer/dedup sources *were* fetched (AV1/VVC, JPEG XL, Opus, FastCDC/USENIX, casync, erasure coding) but their claims did not reach the verified top-25. Those halves are therefore **fetched-but-unverified**, not "no evidence found." A focused re-run closes the gap.

---

## 1. Verified findings — telemetry / time-series compression

### The lossless floating-point frontier (moves fast)
`Gorilla (2015) → Chimp/Chimp128 (2022) → Elf (2023) → ALP (SIGMOD 2024) → Pcodec (2025)`

| Method | Result | Source |
|---|---|---|
| **Chimp128** | avg **39%/40%** smaller bits/value than FPC/Gorilla (up to 44%). bits/value: Chimp128 **26.44** vs Gorilla 47.79, FPC 47.38, Chimp 43.57 | VLDB v15, Liakos 2022 |
| **Elf** | **+12.4%** over Chimp128, **+43.9%** over Gorilla (22 datasets). Matches **Xz** ratio at **~4.86%** of its compress time, ~13% of decompress time. Mechanism: erase trailing mantissa bits → XOR → many trailing zeros → exact restore. O(N) time, O(1) space, streaming | VLDB v16, Li 2023 |
| **Pcodec** | **Best ratio of all algorithms** in an independent 2025 benchmark (ETH/ABB) — beats Brotli, LZMA, bzip2, Zstd, Sprintz. **29–94%** higher ratio. Approaches the **Shannon limit for smooth (SIID) distributions**. Pareto-front (only Sprintz faster) | arXiv 2510.07015, 2502.06112 |
| **Sprintz** | forecaster (delta/FIRE) + bit-packed zigzag errors + RLE zero-blocks + Huff0. UCR-best vs Zstd/LZ4/Zlib/FastPFOR. <1KB memory, >3GB/s decode. *Caveat: a 2025 study finds it underperforms Zstd/Brotli on un-preprocessed data* | arXiv 1808.02515 |

### The single biggest lever: cheap domain pre-transforms
Delta-coding **alone** adds **>10 percentage points** to Brotli/bzip2 on UCR/PAMAP2 (Brotli UCR 0.31→0.43; bzip2 PAMAP2 0.35→0.47). This is *why* DRH, Sprintz and Pcodec bake delta in by design. XOR-float, bit-packing and run-length play the same role in Gorilla/Chimp/Elf. **The pre-transform matters more than the entropy coder.** [arXiv 2510.07015]

### Floats are intrinsically hard
FCBench (33 datasets, 13 compressors): **median compression ratio only 1.16** (outliers 2.0–22.8). Group medians: dictionary/entropy 1.309 > prediction (Lorenzo) 1.219 > delta 1.116. Best overall average = **bitshuffle+zstd at 1.466**. [VLDB v17, FCBench 2024]

### Data character dominates the codec choice
Ratio swings ~40× based on the data, not the algorithm:
- **Sparse:** RAKE hits **47.4×** at sparsity 0.002 (theoretical max 48.0); collapses to ~1.2× at 0.25.
- **Low-cardinality / long constant runs:** up to **14×** (AMPds2 ≈93% reduction).
- **Lossy on suitable data:** CORAD ~**25×**, Piecewise-Polynomial ~**50×**.

[arXiv 2101.08784 — ACM Computing Surveys 2022]

### Frontier direction: graph-based, format-aware composition
**OpenZL** (Meta, by the zstd authors): a DAG of composable codecs with a universal self-describing decoder. Beats the best ratio of xz/zstd-19/gzip on **all** structured datasets tested, ~order-of-magnitude faster than xz. **~2× zstd ratio on ERA5 climate floats** (11.20 vs 5.60), while also beating zstd on speed.
*Caveat (disclosed): TRAINED, per-dataset compressors on STRUCTURED data; only ties zstd on unstructured text; CSV parsing caps throughput ~64MB/s.* [arXiv 2510.03203, Oct 2025]

### Entropy-coding floor: ANS / tANS / FSE
ANS gives arithmetic-coding precision (fractional bits, approaching −log₂P) at Huffman-like cost — single-state table, a few KB for a 256-symbol alphabet. Zstandard's FSE is a tANS coder.
⚠️ **Two specific ANS-vs-Huffman speed-multiplier claims were REFUTED (1-2 votes).** Do **not** cite "~50% faster than Huffman" or "~10× faster than arithmetic." The *mechanism* claim survived; the *speed numbers* did not. [Duda 1311.2540; Meta zstd blog]

### Trained dictionaries (small records)
A trained zstd dictionary took ~850KB of small GitHub-user JSON from **2.8× → 6.9×** (300KB→122KB). zstd is ~3-5× faster than zlib at equal ratio, or 10-15% smaller at equal speed. Benefit is scoped to the sub-KB regime. [Meta Engineering 2016]

### Taxonomy (organizing frame)
Dictionary-based (TRISTAN, CORAD, A-LZSS) · Functional approximation (lossy, settable error) · Autoencoders · Sequential (DRH, Sprintz, RLBE, RAKE = delta + RLE + Huffman/Fibonacci). [arXiv 2101.08784]

---

## 2. Gaps (fetched, not verified — treat as open)
- **Sharing/transfer:** FastCDC/content-defined chunking, rsync/zsync/casync/bsdiff delta-sync, content-addressed storage, P2P/CDN, erasure coding — **zero surviving claims.** The "ratio-aware transfer" synthesis is unverified.
- **Media:** AV1, VVC/H.266, JPEG XL, AVIF, HEIC, Opus, FLAC successors — **zero surviving claims.**

Cause = verification budget (25/117), not absent sources.

---

## 3. Opportunities — more-efficient directions
*(My engineering synthesis, grounded in the verified primitives above; not separately verified. The research's own open-question #4 — "does the combined stack beat each stage alone?" — is untested by anyone.)*

1. **Ratio-aware transfer stack.** Dedup systems (FastCDC) today compress chunks with *generic* zstd, leaving the >10pp domain-pre-transform win on the table. Pipeline: content-defined chunk → domain pre-transform (delta/XOR/bitshuffle) → format-aware DAG (OpenZL-style) → FSE/ANS. Every stage is verified-strong alone; end-to-end is unmeasured.
2. **Online per-block codec routing.** Data character swings ratio 1.2×↔47×. A cheap statistical probe per chunk (sparsity, cardinality, run-length) routes each block to the best codec. Non-AI router; underexplored.
3. **Cross-series delta for telemetry.** TSDBs compress each series independently, but N hosts emit near-identical metric streams. Delta *across* series + dictionary on label-sets exploits redundancy current systems ignore.
4. **Schema-trained shipped dictionaries.** Telemetry is tons of tiny structured records — exactly the regime where dicts give 2.8×→6.9×. Sender+receiver share a schema-trained dict so small-record transfer collapses.
5. **Pcodec-style binning + regime detection.** Pcodec is near-Shannon on *smooth* distributions; real telemetry has bursts/regime changes. Segment on change-points, bin per-segment.

---

## 4. Caveats
- **Single-source findings:** Elf, Sprintz, FCBench, OpenZL, the survey, the zstd blog each rest on one primary source — mitigated by top-tier peer review or codec-author provenance + reproduced/open artifacts, but not multi-source-corroborated.
- **Vendor/self-benchmark bias:** OpenZL and the zstd-dictionary numbers are self-reported (Meta). OpenZL's wins are specifically TRAINED, per-dataset, STRUCTURED — do not generalize to arbitrary data.
- **Moving frontier:** "Best" labels are as-of-2025. ALP (SIGMOD 2024) likely beats Elf but was not itself a surviving claim.
- **Ratio vs speed:** Some "best ratio" results (Pcodec, Sprintz-high) carry a speed cost.

---

## 5. Sources (verified set)
- [Chimp — VLDB v15](https://www.vldb.org/pvldb/vol15/p3058-liakos.pdf)
- [Elf — VLDB v16](https://www.vldb.org/pvldb/vol16/p1763-li.pdf)
- [FCBench — VLDB v17](https://www.vldb.org/pvldb/vol17/p1418-tao.pdf)
- [Sprintz — arXiv 1808.02515](https://arxiv.org/pdf/1808.02515)
- [Pcodec independent benchmark — arXiv 2510.07015](https://arxiv.org/pdf/2510.07015)
- [Pcodec paper — arXiv 2502.06112](https://arxiv.org/pdf/2502.06112)
- [OpenZL — arXiv 2510.03203](https://arxiv.org/pdf/2510.03203)
- [Time-series survey — arXiv 2101.08784](https://arxiv.org/pdf/2101.08784)
- [ANS — Duda arXiv 1311.2540](https://arxiv.org/abs/1311.2540)
- [Zstandard — Meta Engineering](https://engineering.fb.com/2016/08/31/core-infra/smaller-and-faster-data-compression-with-zstandard/)
