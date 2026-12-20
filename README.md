# rattle-columnar

A formally verified, high-performance **columnar execution library in [Rattle](https://github.com/anthropics/rattle)**, built directly on Apache Arrow-compatible memory buffers. It includes reusable columnar primitives, a 5-tier fused filter + project benchmark (including a **proved AVX-512 \`asm fn\`** kernel), and fused **decode/decompress + filter + project** pipelines that never materialize intermediate uncompressed columns.

This repository is the **Project A (Rattle Native Execution)** implementation. Coordination, experiment records, and cross-project findings live in the research hub: **[Zu67/rattle-research-hq](https://github.com/Zu67/rattle-research-hq)**.

It is kept independent of Spark. Project B, the Spark-to-Rattle optimizing compiler, is tracked separately in the HQ repo.

## Contents

- [Environment](#environment)
- [Phase 1: feasibility (Q1–Q6)](#phase-1-feasibility-q1q6)
- [Phase 2: primitives library](#phase-2-verified-primitives-library-col_lib)
- [Phase 2: 5-tier A–E benchmark](#phase-2-5-tier-benchmark-a--e)
- [Phase 2: fused decode/decompress + filter + project](#phase-2-fused-decodedecompress--filter--project)
- [Phase 3 (Pass 2): superoptimization, templates & Pillar 5 benchmarks](#phase-3-pass-2-superoptimization-templates--pillar-5-benchmarks)
- [Verification boundary & negative findings](#verification-boundary--negative-findings)
- [Architectural recommendation](#architectural-recommendation)
- [Repository layout](#repository-layout)
- [Reproducing](#reproducing)

## Environment

| Item | Value |
|---|---|
| CPU | 8-vCPU Intel Xeon x86-64 with AVX2 and full AVX-512 (\`avx512f/dq/cd/bw/vl/vbmi/vbmi2/vnni/vpopcntdq\`) |
| Memory / OS | 15 GiB RAM, Linux 6.12 x86-64 |
| Rattle | Prebuilt \`rattle\` + AnTT from [\`anthropics/rattle\`](https://github.com/anthropics/rattle) (built from the upstream bootstrap bundle) |
| Baselines | PyArrow 26.0.1 (\`pyarrow.compute\`), GCC 14.2.0 (\`-O3 -march=native\` scalar and explicit AVX-512 intrinsics), Python \`zlib\` |
| Timing | Median (p50) wall-clock latency unless stated otherwise |

All paths were checked bit-for-bit against PyArrow (and against the C baselines where applicable).

## Phase 1: feasibility (Q1–Q6)

Full report: [\`phase1/PHASE1_REPORT.md\`](phase1/PHASE1_REPORT.md). Raw data: [\`phase1/q4_results.json\`](phase1/q4_results.json), [\`phase1/q5_q6_results.json\`](phase1/q5_q6_results.json).

| Question | Verdict | Measured result |
|---|---|---|
| **Q1.** Arrow-compatible buffers | **Yes**: safe, zero-copy | Arrow value arrays (\`&[i64]\`, \`&mut [i64]\`), LSB-first validity bitmaps (\`&[u8]\`), and UTF-8 \`offsets\`/\`data\` (\`&[i32]\`, \`&[u8]\`) map directly onto safe Rattle slices. The kernel ran straight on PyArrow buffers with no copy, matched PyArrow bit-for-bit from 100K to 8M rows, and passed crate-level AnTT verification in **2.30 s**. |
| **Q2.** In-process calls from Python/Rust/JVM | **Yes**, with a verification caveat | Rattle builds C-ABI \`.so\` libraries (\`extern "C"\` exports + \`rattle link --unproved --image\`) in **88 ms**. Python \`ctypes\` calls them in-process. Crate-level proofs cover all the Rattle code, but \`rattle verdict --image\` refuses exported \`extern "C" fn\` symbols (see the boundary section). |
| **Q3.** Persistent verified worker | **Yes**, fully verdict-verified | A **111 KB** static-PIE x86-64 persistent worker passed end-to-end \`rattle verdict -O3\` in **4.81 s**, with zero \`--unproved\`, zero glibc, and zero foreign axioms. It talks over \`memfd\` (\`pread64\`/\`pwrite64\`) or pipes, because \`std::os::linux\` has no \`mmap\`. |
| **Q4.** Minimum transfer overhead | **0.359 µs** (\`.so\`) / **10.5 µs** (worker) | See the tables below. |
| **Q5.** Programmatic compile + verify | **Yes** | \`rattle_driver.py\` calls the CLI directly, with no Bazel step. It compiles and verdict-verifies a generated kernel in **2.02–2.15 s** and **rejected** a mutated body (\`a * 2 + b\`) in **1.16 s**. |
| **Q6.** Composable verified primitives | **Yes** | The library crate \`col_primitives\` verified in **1.82 s**. The downstream \`col_query\` crate proved its caller postconditions in **2.29 s** using only the primitives' exported \`ensures\` clauses. |

### Q4 control overhead (no-op, 0 bytes)

| Transport | p50 |
|---|---:|
| In-process \`.so\` (\`ctypes\`) | **0.359 µs** |
| Persistent \`verdict\` worker (pipe ping) | **10.461 µs** |
| Spawn a \`verdict\` static ELF per call | **247.242 µs** |

### Q4 end-to-end filter + project

Query: \`SELECT (a * 3 + b) WHERE a > 100 AND b IS NOT NULL AND c < 500\`, with 20% nulls in \`b\` and about 16% selectivity.

| Rows | Path | p50 | Throughput | vs PyArrow |
|---|---|---:|---:|---:|
| 1K (~25 KB) | **In-process Rattle \`.so\` (zero-copy)** | **3.33 µs** | 7.60 GB/s | **41.0x faster** |
| | Persistent \`verdict\` worker (\`memfd\`) | 16.68 µs | 1.52 GB/s | 8.2x faster |
| | Persistent \`verdict\` worker (pipe) | 24.22 µs | 1.05 GB/s | 5.6x faster |
| | Spawn per call (\`memfd\`) | 352.52 µs | 0.07 GB/s | 0.39x |
| | PyArrow compute | 136.49 µs | 0.19 GB/s | 1.0x |
| 128K (~3.25 MB) | **In-process Rattle \`.so\` (zero-copy)** | **126.39 µs** | **25.72 GB/s** | **4.6x faster** |
| | Persistent \`verdict\` worker (\`memfd\`) | 451.98 µs | 7.19 GB/s | 1.29x faster |
| | Persistent \`verdict\` worker (pipe) | 1,425.26 µs | 2.28 GB/s | 0.41x |
| | Spawn per call (\`memfd\`) | 2,724.62 µs | 1.19 GB/s | 0.21x |
| | PyArrow compute | 584.58 µs | 5.56 GB/s | 1.0x |
| 8M (~203 MB) | **In-process Rattle \`.so\` (zero-copy)** | **17.88 ms** | **11.36 GB/s** | **2.74x faster** |
| | Persistent \`verdict\` worker (\`memfd\`) | 68.27 ms | 2.98 GB/s | 0.72x |
| | Persistent \`verdict\` worker (pipe) | 142.99 ms | 1.42 GB/s | 0.34x |
| | Spawn per call (\`memfd\`) | 192.91 ms | 1.05 GB/s | 0.25x |
| | PyArrow compute | 49.00 ms | 4.15 GB/s | 1.0x |

## Phase 2: verified primitives library (\`col_lib\`)

Full report: [\`phase2/PHASE2_REPORT.md\`](phase2/PHASE2_REPORT.md). Source: [\`phase2/primitives/\`](phase2/primitives/). Raw data: [\`phase2/results/primitives_bench.json\`](phase2/results/primitives_bench.json).

\`col_lib\` has **21 primitives across 9 families**: Arrow LSB-first null bitmaps, vectorized filtering/selection, \`i64\`/\`i32\` comparisons and arithmetic, \`CASE WHEN\` with null propagation, zero-copy Arrow UTF-8 string scans, 10-bit bit packing/unpacking, dictionary decoding, RLE decoding, and fused filter + project.

- **Verification:** full crate AnTT proof (`contracts + theorem + typing`) in **3.80 s**. Every function is `#[total]` and `#[never_panics]` with **Level 3** memory/bounds safety and termination. **Level 5 equality functional correctness** (against pure AnTT specs in `phase2/primitives/specs_lib.antt`, with 5 negative mutations rejected including a `return 0` stub) is proved for `col_fused_filter_project_i64` (via `fused_row_matches` + `fused_row_project`), `bitmap_is_valid`, and scalar `checked_mul3_add_i64`; the remaining exported primitives currently prove Level 3 count/length bounds only. `phase2/primitives/fused_verdict_check.rt` links `col_lib::col_fused_filter_project_i64` into a static-PIE binary that passes `rattle verdict -O3` (3.49 s) for machine-code safety/refinement without a functional contract on `main` (while `.so` builds remain linked `--unproved`).
- **Build:** zero-copy C-ABI \`libcol_lib.so\` (151 KB) in **182 ms**.

N = 1,000,000 rows (UTF-8 tests: 500,000 strings / 7.3 MB). p50 latency.

| Primitive | Rattle \`.so\` | C \`-O3 -march=native\` | PyArrow | Rattle vs PyArrow | Rattle vs C |
|---|---:|---:|---:|---:|---:|
| \`bitmap_and\` (125 KB) | 4.5 µs | 4.2 µs | 8.7 µs | **1.96x** | 0.93x |
| \`bitmap_popcount\` (1M bits) | 4.2 µs | 2.7 µs | 12.3 µs | **2.97x** | 0.64x |
| \`cmp_gt_i64_bitmap\` | 425.8 µs | 393.2 µs | 523.2 µs | **1.23x** | 0.92x |
| \`mul3_add_i64\` | 800.3 µs | 859.6 µs | 1,595.7 µs | **1.99x** | **1.07x** |
| \`filter_gt_to_sel\` (u32 selection) | 463.6 µs | 866.6 µs | 1,995.4 µs | **4.30x** | **1.87x** |
| \`take_i64\` (gather) | 351.3 µs | 354.2 µs | 439.1 µs | **1.25x** | **1.01x** |
| \`filter_by_bitmap_i64\` | 543.0 µs | 635.4 µs | 1,103.9 µs | **2.03x** | **1.17x** |
| \`case_when_i64\` (with nulls) | 818.3 µs | 884.4 µs | 1,301.6 µs | **1.59x** | **1.08x** |
| \`utf8_prefix_match\` (500K) | 1,382.5 µs | 1,224.5 µs | 1,519.0 µs | **1.10x** | 0.89x |
| \`utf8_byte_scan\` (7.3 MB) | 205.9 µs | 2,218.6 µs | N/A | N/A | **10.78x** |
| \`pack_u10\` (10-bit) | 452.1 µs | 503.1 µs | N/A | N/A | **1.11x** |
| \`unpack_u10\` (10-bit) | 359.6 µs | 434.4 µs | N/A | N/A | **1.21x** |
| \`dict_decode_i32_i64\` | 425.5 µs | 632.6 µs | 973.6 µs | **2.29x** | **1.49x** |
| \`rle_decode_i64\` (100K runs) | 334.9 µs | 339.3 µs | N/A | N/A | **1.01x** |

Rattle beat PyArrow on every primitive that has a PyArrow equivalent (1.10x–4.30x), and it matched or beat \`gcc -O3 -march=native\` on 10 of the 14 primitives.

## Phase 2: 5-tier benchmark (A–E)

Query: \`SELECT (a * 3 + b) AS result FROM data WHERE a > 100 AND b IS NOT NULL AND c < 500\`, with 20% nulls in \`b\` and 16.9% selectivity. Raw data: [\`phase2/results/bench_ae.json\`](phase2/results/bench_ae.json).

**Tier E (proved AVX-512 \`asm fn\`).** \`avx512_pred_tile\` runs on 2048-row tiles. It uses ZMM registers and k-masks to build the combined predicate mask, then compacts sparsely with \`trailing_zeros()\`. AnTT proves functional machine-code equivalence for the 256-byte predicate mask tile (`avx512_pred_tile` vs `pred_byte_ref`); the surrounding compaction/projection loops (`fused_scalar_u64` / `fused_avx512_u64`) currently prove Level 3 bounds (`result <= n`) and memory safety only. The build used \`rattle verdict -O3 --processor x86-64-v4+vbmi2+vnni+vpopcntdq\` and took **5.86 s** (3.57 s theorem + 2.25 s verdict). It produced a 121,968-byte static-PIE ELF with zero \`--unproved\`, zero glibc, and zero foreign axioms, and \`objdump -d\` confirmed the AVX-512 instructions.

### 128K rows (L3-resident, 3.34 MB effective I/O)

| Tier | Description | p50 | BW (GB/s) | vs PyArrow | Intermediate MB |
|---|---|---:|---:|---:|---:|
| A | PyArrow, separate compute ops | 546.3 µs | 6.11 | 1.00x | 0.61 (8 buffers) |
| B1 | C fused scalar (\`gcc -O3 -march=native\`) | 129.1 µs | 25.88 | 4.23x | 0 |
| B2 | C explicit AVX-512 intrinsics (\`vpcompressq\`) | 83.6 µs | 39.95 | **6.54x** | 0 |
| C | Separate Rattle primitives (\`.so\`) | 273.9 µs | 12.20 | 1.99x | 2.16 (6 buffers) |
| D1 | Fused scalar Rattle (zero-copy \`.so\`) | 114.0 µs | 29.29 | **4.79x** | 0 |
| D2-c | Fused scalar Rattle (\`verdict -O3\`, compute only) | 110.8 µs | 30.16 | 4.93x | 0 |
| D2-e | Fused scalar Rattle (\`verdict -O3\`, \`memfd\` end-to-end) | 586.5 µs | 5.69 | 0.93x | 4.21 |
| **E-c** | **Verified AVX-512 \`asm fn\` (\`verdict -O3\`, compute only)** | **86.1 µs** | **38.79** | **6.35x** | 0 |
| E-e | Verified AVX-512 \`asm fn\` (\`verdict -O3\`, \`memfd\` end-to-end) | 545.0 µs | 6.13 | 1.00x | 4.21 |

### 8M rows (DRAM-bound, 213.7 MB effective I/O)

| Tier | Description | p50 | BW (GB/s) | vs PyArrow | Intermediate MB |
|---|---|---:|---:|---:|---:|
| A | PyArrow, separate compute ops | 52.42 ms | 4.08 | 1.00x | 39.35 (8 buffers) |
| B1 | C fused scalar (\`gcc -O3 -march=native\`) | 20.18 ms | 10.59 | 2.60x | 0 |
| B2 | C explicit AVX-512 intrinsics (\`vpcompressq\`) | 10.32 ms | 20.70 | **5.08x** | 0 |
| C | Separate Rattle primitives (\`.so\`) | 43.77 ms | 4.88 | 1.20x | 138.41 (6 buffers) |
| D1 | Fused scalar Rattle (zero-copy \`.so\`) | 16.89 ms | 12.65 | **3.10x** | 0 |
| D2-c | Fused scalar Rattle (\`verdict -O3\`, compute only) | 18.24 ms | 11.72 | 2.87x | 0 |
| D2-e | Fused scalar Rattle (\`verdict -O3\`, \`memfd\` end-to-end) | 97.28 ms | 2.20 | 0.54x | 269.48 |
| **E-c** | **Verified AVX-512 \`asm fn\` (\`verdict -O3\`, compute only)** | **14.43 ms** | **14.81** | **3.63x** | 0 |
| E-e | Verified AVX-512 \`asm fn\` (\`verdict -O3\`, \`memfd\` end-to-end) | 87.81 ms | 2.43 | 0.60x | 269.48 |

Fusion matters a lot. At 128K rows, fused scalar Rattle (D1) is 2.4x faster than separate Rattle primitives (C), and it beats fused scalar C. The proved AVX-512 kernel comes within 3% of hand-written C AVX-512 at 128K rows, but it trails C AVX-512 at 8M rows (14.43 ms vs 10.32 ms), where C uses \`vpcompressq\` compaction. A Rust baseline ([\`phase2/bench/rust_b3.rs\`](phase2/bench/rust_b3.rs)) was written but **not measured**, because no \`rustc\` toolchain was installed on the box.

## Phase 2: fused decode/decompress + filter + project

### 3A: RLE + 10-bit FOR + dictionary (4.2x compression)

\`c\` is RLE-encoded in 32-row runs, and 75% of those runs (\`c >= 500\`) are skipped in O(1). \`a\` is 10-bit bit-packed Frame-of-Reference and is unpacked only when needed. \`b\` is dictionary-encoded and decoded only for rows that survive. Source: [\`phase2/fused/fused_encoded.rt\`](phase2/fused/fused_encoded.rt). Raw data: [\`phase2/results/fused_encoded_bench.json\`](phase2/results/fused_encoded_bench.json). Verification took 2.76 s, and the \`.so\` compiled in 120 ms.

| Scale | Pipeline | p50 | vs unfused PyArrow | Intermediate materialized |
|---|---|---:|---:|---:|
| 128K | Decode all, then PyArrow compute | 832.8 µs | 1.00x | 3.69 MB |
| 128K | Decode all, then fused Rattle \`.so\` | 332.3 µs | 2.51x | 3.69 MB |
| 128K | C \`-O3 -march=native\`, fused on encoded data | 64.8 µs | 12.86x | 0 |
| 128K | **Verified Rattle \`.so\`, fused on encoded data** | **62.8 µs** | **13.26x** | **0** |
| 8M | Decode all, then PyArrow compute | 84.37 ms | 1.00x | 235.93 MB |
| 8M | Decode all, then fused Rattle \`.so\` | 55.98 ms | 1.51x | 235.93 MB |
| 8M | C \`-O3 -march=native\`, fused on encoded data | 4.39 ms | 19.21x | 0 |
| 8M | **Verified Rattle \`.so\`, fused on encoded data** | **4.21 ms** | **20.06x** | **0** |

### 3B: verified streaming RFC 1950 \`zip::decompress\` + filter + project

This links Rattle's prebuilt, formally proved \`zip::decompress\` into one \`rattle verdict -O3\` static-PIE binary (144,856 bytes). Building and verifying it took 5.98 s, with zero \`--unproved\`. It decompresses one 2048-row page at a time into a single reusable **49.4 KB** scratch buffer, then immediately filters and projects that page. Source: [\`phase2/fused/fused_zlib_stream.rt\`](phase2/fused/fused_zlib_stream.rt). Raw data: [\`phase2/results/fused_zlib_bench.json\`](phase2/results/fused_zlib_bench.json).

| Scale | Pipeline | p50 | Speedup | Uncompressed throughput | Peak uncompressed RAM |
|---|---|---:|---:|---:|---:|
| 1M rows (5.59 MB → 25.3 MB) | Python \`zlib\` → PyArrow compute | 74.41 ms | 1.00x | 340.0 MB/s | 25.30 MB |
| | Python \`zlib\` → fused Rattle \`.so\` | 69.62 ms | 1.07x | 363.4 MB/s | 25.30 MB |
| | **Rattle \`verdict\` stream (\`memfd\` end-to-end)** | **19.19 ms** | **3.88x** | **1,318.0 MB/s** | **49.4 KB** |
| | **Rattle \`verdict\` stream (compute only)** | **17.78 ms** | **4.18x** | **1,422.5 MB/s** | **49.4 KB** |
| 4M rows (22.36 MB → 101.2 MB) | Python \`zlib\` → PyArrow compute | 285.32 ms | 1.00x | 354.6 MB/s | 101.19 MB |
| | Python \`zlib\` → fused Rattle \`.so\` | 269.62 ms | 1.06x | 375.3 MB/s | 101.19 MB |
| | **Rattle \`verdict\` stream (\`memfd\` end-to-end)** | **80.90 ms** | **3.53x** | **1,250.8 MB/s** | **49.4 KB** |
| | **Rattle \`verdict\` stream (compute only)** | **71.55 ms** | **3.99x** | **1,414.3 MB/s** | **49.4 KB** |

At 4M rows, peak uncompressed column memory drops by **2,048x** (101.19 MB → 49.4 KB).


## Phase 3 (Pass 2): superoptimization, templates & Pillar 5 benchmarks

Full report: [`PHASE3_REPORT.md`](PHASE3_REPORT.md). Raw data: [`phase3/results/pass2b_results.json`](phase3/results/pass2b_results.json).

- **Multi-ISA Level-5 verified worker (`phase3/superopt_worker/`):** Scalar, AVX2 `asm fn` (`vpcmpgtq` + `vmovmskpd`), AVX-512 `asm fn` (`vpcmpgtq` + `vpcmpltq` + `kmovb`), verified runtime dispatch, direct Dictionary-encoded, and direct RLE-encoded kernels all prove **Level-5 exact output equality** under `rattle verdict -O3` (~6.9 s total).
- **Architecture B template emitter (`phase3/templates/emitter.py`):** Parameterized AVX2/AVX-512 kernel + AnTT spec/proof generator for Project B (`rattle-spark`).
- **Pillar 5 adversarial benchmarks (4M PCG64 signed `int64` rows, bit-for-bit SHA-256 verified):**
  - **Wins:** Rattle AVX-512 beats PyArrow 26.0.1 by **2.38×–4.33×** and single-threaded DuckDB 2.0.1 by **1.65×–4.25×** across all selectivities (1%–90%), and beats GCC 14.2.0 `-O3 -march=native` auto-vec by **6.36×** at 1% sel and **2.90×** at 10% sel. Direct RLE beats Rattle decode+AVX-512 by **1.24×–2.06×** across all 6 configs.
  - **Honest losses:** Hand-tuned C AVX-512 with hardware `vpcompressq` beats Rattle AVX-512 (**1.29×** at 1% sel to **4.90×** at 50% sel) because Rattle currently compacts the verified AVX-512 byte mask with a scalar loop; scalar direct-dict loses to decode+AVX-512 for both C and Rattle due to branch misprediction on random codes; `superopt_worker` `VmHWM` is 256.7 MiB vs C standalone 105.8 MiB at 4M rows due to `memfd` staging.
- **Reproduce:** `python3 phase3/verify_pass2.py && python3 phase3/bench_pass2.py`

## Verification boundary & negative findings

**What is formally verified:**

| Artifact | Level | Proved by AnTT | Trusted computing base |
|---|---|---|---|
| `col_lib`, `fused_encoded`, `arrow_kernel` (`.so`) | Crate-level (`contracts + theorem + typing`) | **Level 3** (`#[total]`, `#[never_panics]`, memory safety, slice bounds, count/length bounds) across all exported primitives; **Level 5 equality functional correctness** (`specs_lib.antt`, 5 negative mutations rejected including `return 0` stub) for `col_fused_filter_project_i64`, `fused_row_matches`, `fused_row_project`, `bitmap_is_valid`, and scalar `checked_mul3_add_i64` (Phase 1 `arrow_kernel` and Phase 2 `fused_encoded` are Level 3 only) | The final `rattle link --unproved`, the foreign Python/C caller (which must uphold `requires`: valid, non-aliasing buffers and lengths), and `libc.so.6` |
| `fused_verdict_check`, `verified_worker`, `avx512_col_worker`, `fused_zlib_stream` (static-PIE ELF) | **Full end-to-end `rattle verdict -O3`** | x86-64 machine-code equivalence, compiler backend, and ELF linking: machine-code safety/refinement of `fused_verdict_check` (links Level-5 `col_fused_filter_project_i64`, no functional contract on `main`), proved signed `int64` AVX-512 (`vpcmpltq`) and AVX2 (`vpcmpgtq`) predicate-mask equivalence AND **Level-5 equality functional correctness** (`result ≡ length (fused_expected ...)` and `take result out.new ≡ fused_expected ...`) across `avx512_col_worker` (D2 + E), `phase3/superopt_worker` (Scalar, AVX2, AVX-512, multi-variant Dispatcher, Direct Dictionary, and Direct RLE), and RFC 1950 `zip::decompress` (outer 3B query wrapper is Level 3) | The AnTT proof checker, Linux syscalls, and x86-64 hardware |

**Negative findings and limitations (kept as measured):**

1. **\`rattle verdict --image\` refuses exported \`extern "C" fn\` symbols**, because foreign callers cannot be held to \`requires\`. As a result, every zero-copy \`.so\` is linked with \`--unproved\`. The Rattle code itself is still crate-verified.
2. **\`std::os::linux\` has no \`mmap\`**, by design, to preserve separation logic. A verdict-verified worker therefore cannot map shared memory without copying. It has to copy through \`pread64\`/\`pwrite64\`, and that copy takes **about 84% of end-to-end runtime** on uncompressed DRAM-bound columns. At 8M rows, tier E took 14.43 ms of compute but 87.81 ms end-to-end.
3. **Unproved \`.so\` builds lower \`asm fn\` to its scalar reference.** Compiling the AVX-512 crate to a \`.so\` produced **0** ZMM instructions. Only \`rattle verdict --processor x86-64-v4+...\` emits the proved AVX-512 machine code.
4. **No zero-copy slice reinterpretation.** \`&[u8]\` read through \`pread64\` cannot be cast to \`&[i64]\`, so the worker needs an explicit \`bytes_to_i64\` pass before calling the \`&[i64; 2048]\` AVX-512 kernels.
5. **Spawning a verified process per call is too slow**: 247 µs per no-op call, which is slower than PyArrow at every size tested.

## Architectural recommendation

Use two targets:

1. **In-memory, uncompressed Arrow (Python/Rust/JVM host): crate-verified, zero-copy \`.so\`.** This removes all copy overhead. Fused kernels run 3.1x–20.1x faster than PyArrow. The FFI boundary is small and can be audited: a thin host wrapper checks slice lengths and alignment against \`requires\`.
2. **Compressed storage/page scans (decompress/decode + filter + project): a \`rattle verdict -O3\` persistent worker.** When the worker owns decompression, it receives compressed pages (about 4.5x smaller) and returns only the rows that pass the filter. The \`memfd\` transfer then drops to about 11% of runtime. This gives a 3.5x–4.0x end-to-end speedup over Python \`zlib\` + PyArrow, 2,048x lower peak RAM, full end-to-end verdict proofs, and access to proved AVX-512 \`asm fn\` kernels.

Toolchain changes that would help: (a) a verified aligned \`&[u8]\` → \`&[i64]\` chunk view, (b) \`--processor\` support for \`rattle object\` when a \`.theorem\` is supplied, and (c) a \`verdict --shared-library\` mode with runtime \`requires\` checks at \`extern "C"\` entry points.

## Repository layout

\`\`\`
.
├── README.md
├── LICENSE                      MIT
├── phase1/                      Feasibility Q1–Q6
│   ├── PHASE1_REPORT.md
│   ├── rattle_driver.py         Programmatic compile / verify / .so builder (direct CLI)
│   ├── arrow_kernel.rt + arrow_kernel_invariants.antt   Q1/Q2 zero-copy Arrow kernel
│   ├── verified_worker.rt + verified_worker_invariants.antt  Q3 persistent verdict worker
│   ├── col_primitives.rt, col_query.rt                   Q6 compositional verification
│   ├── gen_cold_run.rt, gen_warm_run.rt, gen_buggy.rt     Q5 codegen + negative mutation test
│   ├── smoke_bin.rt, smoke_so.rt, auto_proof.antt
│   ├── bench_q4_transport.py
│   └── q4_results.json, q5_q6_results.json
└── phase2/                      Primitives, A–E benchmark, fused pipelines
    ├── PHASE2_REPORT.md
    ├── rattle_driver.py
    ├── primitives/              col_lib.rt + invariants (21 primitives)
    ├── bench/                   bench_primitives.py, bench_ae.py, col_c.c, rust_b3.rs (unmeasured)
    │   ├── avx512_col_worker/   Tier D2/E persistent worker + PredTile AVX-512 proofs
    │   └── avx512_worker/       AVX-512 asm fn smoke test + proofs
    ├── fused/                   fused_encoded(.rt/.c), fused_zlib_stream.rt, bench_3a.py, bench_3b.py
    └── results/                 primitives_bench.json, bench_ae.json, fused_encoded_bench.json, fused_zlib_bench.json
\`\`\`

Compiled artifacts (\`.so\`, static ELFs, \`.rto/.rti/.rtc/.rtb/.rtg\`, \`.theorem\`, \`.contracts\`, proof caches) are not committed. The build steps below regenerate them.

## Reproducing

Requirements: a built \`anthropics/rattle\` toolchain (the \`rattle\` binary, prebuilt stdlib crates, and checked logic), GCC, Python 3 with PyArrow, and an x86-64 CPU with AVX-512 for the tier E and 3B \`verdict\` builds.

\`\`\`bash
git clone https://github.com/Zu67/rattle-columnar.git && cd rattle-columnar

# Point the driver at your Rattle build (defaults match the evaluation box).
export RATTLE_ROOT=/path/to/rattle            # contains build/rattle and bazel-bin/
export RATTLE_ANTT_ROOT=/path/to/antt         # optional; defaults to $RATTLE_ROOT/../antt
export RATTLE_CALL_TABLE=/path/to/external/+call_table+call_table/src   # optional; auto-detected from ~/.cache/bazel

python3 phase1/rattle_driver.py               # prints the resolved rattle binary
\`\`\`

\`rattle_driver.py\` exposes three functions. Call them from a short Python script or a REPL:

- \`verify_library(crate_name, root_rt, out_dir, specs=..., proofs=...)\`: crate-level \`contracts + theorem + typing\` for a library.
- \`build_shared_object(crate_name, root_rt, out_dir)\`: C-ABI \`.so\` built with \`-O3 --whole-program\`, linked with \`--unproved\`.
- \`verify_and_build_binary(crate_name, root_rt, out_dir, specs=..., proofs=..., processor=...)\`: a standalone static-PIE executable built with \`theorem\` + \`verdict\`. Pass \`processor="x86-64-v4+vbmi2+vnni+vpopcntdq"\` to get the proved AVX-512 \`asm fn\` code.

Example (phase 2 primitives):

\`\`\`python
import sys; sys.path.insert(0, "phase2")
from rattle_driver import verify_library, build_shared_object
verify_library("col_lib", "phase2/primitives/col_lib.rt", "phase2/work/col_lib_verify")
build_shared_object("col_lib", "phase2/primitives/col_lib.rt", "phase2/work/col_lib_so")
\`\`\`

Proof files (\`*_invariants.antt\`, \`specs_lib.antt\`, \`proof_*.antt\`) are passed through the \`specs\`/\`proofs\` arguments as \`(module_name, path)\` pairs, using the module names that the \`.rt\` sources import in their \`ghost { from ... }\` blocks.

Build the C baselines, then run the benchmarks. By default they read artifacts from \`phase2/work/\` (override with \`RATTLE_COLUMNAR_WORK\`) and overwrite the JSON files in \`phase2/results/\`:

\`\`\`bash
gcc -O3 -march=native -shared -fPIC -o phase2/work/libcol_c.so phase2/bench/col_c.c
gcc -O3 -march=native -shared -fPIC -o phase2/work/libfused_encoded_c.so phase2/fused/fused_encoded_c.c

python3 phase2/bench/bench_primitives.py
python3 phase2/bench/bench_ae.py
python3 phase2/fused/bench_3a.py
python3 phase2/fused/bench_3b.py

# Phase 1 Q4: expects phase1/out_arrow_kernel_so/libarrow_kernel.so and phase1/out_verified_worker/verified_worker
python3 phase1/bench_q4_transport.py
\`\`\`

The benchmark scripts expect these artifact locations, relative to \`phase2/work/\`: \`col_lib_so/libcol_lib.so\`, \`fused_encoded_so/libfused_encoded.so\`, \`avx512_col_worker/avx512_col_worker\`, and \`fused_zlib_stream/fused_zlib_stream\`.

## Post-Review Fixes & Additional Baselines (F-010, F-011, F-012, EXP-001)

- **F-010 (Signed `int64` + Level-5 equality specs on D2 & E workers):** `avx512_col_worker` and `avx512_worker` operate on signed `i64` columns using signed AVX-512 `vpcmpltq` (`objdump -d` confirms `vpcmpltq` present and `vpcmpltuq` absent; `rattle verdict -O3` passes in 3.61–5.67 s / 3.07 s). Both D2 (`fused_scalar_i64`) and E (`fused_avx512_i64`, covering full 2048-row AVX-512 tiles, `compact_mask_byte`, and `< 2048` scalar tail) now carry full Level-5 equality postconditions (`result ≡ length (fused_expected ...)` and `take result out.new ≡ fused_expected ...`). `phase2/bench/test_f010_mutations.py` confirms `rattle theorem` rejects all 5 negative mutants (`a >= 100`, projection `+ 1`, skipped compaction write, D2 `return 0`, E `return 0`), and `phase2/bench/test_f010_signed_regression.py` verifies 12 signed edge-case and partial-tile suites identically across Python Ref, B1, B2, D1, D2, and E.
- **F-011 (Non-periodic random signed data, `phase2/bench/bench_f011_nonperiodic.py`):** On non-periodic random data at mid-selectivities, scalar branch mispredictions reverse the tiled scalar ranking: at 8M rows `rand_16pct`, `gcc -O3` scalar B1 (**46.51 ms** p50) beats D1 Rattle `.so` (**54.10 ms** p50); at 128K `rand_16pct`, B1 (**654.5 µs**) beats D1 (**805.2 µs**). D1 beats B1 on predictable 1%/90% and tiled workloads. The "beats gcc -O3 scalar" claim is therefore scoped to tiled/predictable-branch data only. Level-5 equality-proved and `verdict -O3` verified signed AVX-512 Tier E compute avoids branch misprediction (**109.6 µs** at 128K `rand_16pct`, **17.65 ms** at 8M `rand_16pct` vs C AVX-512 **14.34 ms** and PyArrow **64.98 ms**).
- **F-012 (3B native streaming C baseline on non-periodic signed data, `/workspace/rattle-eval/.venv/bin/python phase2/fused/bench_3b_streaming_c.py`):** Measured like-for-like via `/proc/<pid>/status` `VmHWM` for both standalone C and the Rattle worker. At 1M rows (7.60 MB comp, 15.98% sel): Python `zlib`→PyArrow **96.00 ms**, C stream `zlib` **77.05 ms** (**10.7 MB** VmHWM), C stream `libdeflate` **32.61 ms** (**10.7 MB** VmHWM), Rattle `fused_zlib_stream` (`verdict -O3`) **22.75 ms** compute / **23.89 ms** e2e (**15.9 MB** worker VmHWM). At 4M rows (30.41 MB comp, 15.99% sel): Python `zlib`→PyArrow **369.26 ms**, C stream `zlib` **320.82 ms** (**37.0 MB** VmHWM), C stream `libdeflate` **131.70 ms** (**36.9 MB** VmHWM), Rattle `fused_zlib_stream` **94.87 ms** compute / **99.29 ms** e2e (**62.8 MB** worker VmHWM; Rattle is ~1.5–1.7× higher in `VmHWM` because `Vec::resize(n, 0)` faults the full `n * 8` output buffer upfront whereas C `malloc` only faults written pages).
- **EXP-001 matched C CLI (`phase2/bench/exp001_matched_cli.py`):** Separating `/bin/cat` pipe floor (36–46 ms on 25 MB) from compute: on `events.ndjson`, `rattle_faster_proved_cli` wall p50 is **77.20 ms** vs matched `c_zlib_cli` **76.92 ms** (50.99 ms compute) and `c_libdeflate_cli` **46.44 ms** (22.36 ms compute); on `rows.csv`, Rattle streaming CLI (**53.23 ms**) beats both C CLIs (`libdeflate` **67.10 ms**, `zlib` **110.54 ms**).

## License

[MIT](LICENSE) © 2026 Zubair Tahir
