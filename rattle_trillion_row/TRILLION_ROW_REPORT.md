# Track 6 — The Trillion Row Challenge (live 8-core AVX-512 box run)

**Radical honesty.** One trillion *logical* rows in under 60 seconds is an aspirational target. This report records what was **measured** on the live 8-core AVX-512 box, what was **extrapolated**, and what is **unverified**. No workload was shrunk, skipped, or presented as a unique trillion-row scan when it was a repeated cached tile.

This revision replaces the earlier 4-vCPU cloud-VM report, which never executed Rattle or Spark. Everything below was run on this box: the real `rattle theorem` + `rattle verdict -O3` binaries, real local PySpark `local[8]`, and the C / C++ / Rust / DuckDB / Polars / PyArrow baselines. The cloud-VM raw files (`results/bench_trillion.*`, `results/hardware_profile_cloud_vm_4vcpu.json`, `scaling_chart.svg`) are kept for provenance only and are **not** the numbers of this run.

Repository: `Zu67/rattle-columnar`, additive directory `rattle_trillion_row/` only. Existing crates and files outside it were not modified.

---

## Headline takeaways

Rattle is reported with **two** numbers everywhere, side by side. They have **different scopes** and must not be ratioed against each other or against native engines as if they measured the same work.

1. **Rattle kernel-only (`kernel_ns`)** — time inside the verdict-checked `fused_dispatch_i64` per-tile kernel (Categories A/B only). Scope is **filter + project compaction into `out[]` only**. It does **not** include the unverified accumulator fold, digest, generation, or chunking. **Not apples-to-apples** with any end-to-end C / C++ / scalar Rust / library number.
2. **End-to-end Rattle worker wall (`wall_ns`)** — the whole request inside the verdict binary: kernel + unverified driver (generation, scalar re-check/fold, chunking). **This** is the apples-to-apples column versus native and library end-to-end times.

| Category (8 threads) | Rattle **kernel-only** (`kernel_ns`; not apples-to-apples vs e2e native) | Rattle worker **end-to-end** (`wall_ns`) | Best hand-tuned native **end-to-end** | PySpark local[8] (100M; see Category A caveat) |
|---|---|---|---|---|
| **A** — repeated resident tile, 100B logical | **38.21 s = 2.617e9 rows/s** | **179.36 s = 5.576e8 rows/s** | clang C 4.546e9; C++20 4.130e9; gcc C 3.333e9; **scalar** Rust 5.523e8 | 1.375e6 |
| **B** — unique SplitMix64 stream, Rattle largest measured 10B | **3.99 s = 2.506e9 rows/s** | **26.63 s = 3.754e8 rows/s** | at 100B: C++20 9.868e8; **scalar** Rust 9.705e8 | 1.357e6 |
| **C** — CASE WHEN + NULL, 100B | **no proved kernel** (unverified scalar driver loop) | **118.88 s = 8.412e8 rows/s** | **scalar** Rust 1.703e9; C++20 9.028e8 | 8.856e5 |

- **Apples-to-apples is end-to-end vs end-to-end.** At 100B Category A, 8 threads: Rattle worker e2e 5.576e8 rows/s vs **scalar Rust baseline** 5.523e8 (~1.01×) vs clang C e2e 4.546e9 (clang C is ~8.2× the Rattle worker). The Rust baseline (`baselines/rust_mt.rs`) is **scalar**: safe Rust, no explicit AVX-512 or AVX2 intrinsics. Do **not** quote an unqualified “faster than Rust” from mixed scopes.
- **Kernel-only is a different measurement.** `kernel_ns` at 100B Category A is 2.617e9 rows/s for filter+project compaction only. Native C/C++/Rust wall times include accumulator fold + digest (and for C, a fused single-pass reduce). Comparing 2.617e9 kernel-only to 5.523e8 scalar-Rust e2e as “4.7× faster than Rust” is **not valid**.
- **Mechanical split (Category A, 100B, 8 threads):** the kernel accounts for 38.21 s of the 179.36 s worker wall (21.3%). The remaining **~79%** of end-to-end Category A worker wall time is the **unverified scalar post-kernel re-check + accumulator fold loop** in `w_chunk_ab` (`kernels_worker/main.rt`, lines 531–552). The proved AVX-512 kernel writes compacted survivors to `out[]`; the driver then walks all `m` input rows again in scalar code, re-evaluates the predicate to recover each survivor's logical index, checks `out[w]` against `a*3+b`, and folds count/sum/min/max/digest. The hand-tuned C engines instead fuse filter + project + aggregate in registers in a single pass and never re-scan the tile. (Generation is negligible for A: 0.002 s.)
- **Category B** end-to-end is dominated by scalar SplitMix64 generation plus the same fold; Rattle's 100B B run was skipped by the 240 s time budget (estimated 266 s), so B's largest measured Rattle scale is 10B.
- **Category C** in the Rattle worker is entirely unverified scalar driver code, because the proved kernels do not implement the C predicate / CASE projection. Its `kernel_ns` is **not** a proved-kernel measurement.
- **Library Category A is not a resident-tile loop.** PySpark, DuckDB, Polars, and PyArrow regenerate SplitMix64 columns per chunk from `i % tile` (`host/lib_baselines_mt.py`, `baselines/spark_runner.py`). Native/Rattle Category A reuses one pre-built 65,536-row in-memory tile. **Category B is the apples-to-apples comparison** against those library engines.
- **1T was not run on any engine.** All 1T times are linear extrapolations and are labeled `EXTRAPOLATED_FROM_<N>`.
- Cross-engine parity: 18 (category, scale) groups, **0 disagreements** on count/digest; every group at ≤10M also matches the Python oracle.

---

## 1. Hardware profile (this box)

| Item | Value |
|---|---|
| Host | `grok-bot-vm-161037090` |
| CPU | Intel(R) Xeon(R) Processor |
| Cores | 8 cores, 1 thread/core, cpuset `0-7` |
| cgroup CPU quota | `cpu.max=max 100000` (no CFS quota) |
| Memory | 16386408 kB MemTotal |
| Caches | L1d cache 384 KiB (8 instances), L1i cache 256 KiB (8 instances), L2 cache 16 MiB (8 instances), L3 cache 320 MiB (1 instance) |
| SIMD | AVX2, AVX-512F/DQ/CD/BW/VL, vbmi2, VNNI, VPOPCNTDQ, BF16, FP16, IFMA |
| Compilers | gcc (Debian 14.2.0-19) 14.2.0; Debian clang version 19.1.7 (3+b1); rustc 1.98.1 (48a229cea 2026-09-01) |
| Rattle | `/workspace/rattle-eval/prebuilt/x/rattle/rattle/build/rattle` (the probe only checks PATH/`RATTLE_BIN`, hence its `PENDING` field; verification was run with `RATTLE_BIN` set) |

### STREAM (best of 5) and storage

| Threads | Copy GB/s | Triad GB/s |
|---|---:|---:|
| 1 | 11.95 | 13.11 |
| 2 | 19.96 | 24.13 |
| 3 | 28.31 | 29.82 |
| 4 | 35.04 | 39.42 |
| 5 | 30.91 | 35.54 |
| 6 | 36.43 | 42.14 |
| 7 | 42.36 | 63.09 |
| 8 | 49.71 | 58.29 |

Peak Triad ≈ 63.1 GB/s. O_DIRECT storage: read 1.37 GB/s, write 0.77 GB/s. Raw: `results/hardware_profile.json`.

**Contention caveat.** Other agents' processes (Rattle theorem runs, pytest, browsers) were active on this shared box during parts of the timing, with load average up to ~10–12. Best-of-repeats is used up to 1B; 10B/100B use a single repeat.

---

## 2. Workloads (never conflated)

`WHERE a > 100 AND c < 500 AND b_valid` → `wrap64(a*3+b)` plus exact `count`, `sum_i128`, `min`, `max`, XOR digest of `splitmix(idx ⊕ val)`, coverage `idx_xor`.

| Category | Unique input | Logical rows | Notes |
|---|---|---|---|
| **A — peak compute** | One 65,536-row columnar tile (1.57 MiB) repeated | N | Native/Rattle reuse that resident tile. PySpark/DuckDB/Polars/PyArrow **regenerate** `i % tile` per chunk — not the same loop. Logical rows/s, not unique. |
| **B — unique stream** | SplitMix64(i) for every global index i | N = unique rows | Generation included end-to-end. **Apples-to-apples vs PySpark/DuckDB/Polars/PyArrow.** |
| **C — analytical** | Unique stream + i32 `c`, NULL bitmap, `CASE WHEN`, 12.5% selectivity | N = unique rows | Proved Rattle kernels do not implement C |

---

## 3. Rattle verification on this box

| Artifact | `rattle theorem` | `rattle verdict -O3` | Total | Binary SHA-256 | objdump AVX-512 compares |
|---|---:|---:|---:|---|---|
| `kernels/` (original crate) | 4.410 s | 3.915 s | 8.353 s | `f91c8f4a87d28347842e187964a0926904d71f5d17ded6d877b68848785ef4c1` | 4× `vpcmpgtq`, 2× `vpcmpltq` |
| `kernels_worker/` (timed worker) | 6.892 s | 11.584 s | 18.660 s | `3653d14a4610e56633ba48bb7d9f3a62d1f30703b396b0dfa9050c62d8fc89ef` | 4× `vpcmpeqq`, 4× `vpcmpgtq`, 2× `vpcmpltq` |

Processor target `x86-64-v4+vbmi2+vnni+vpopcntdq`. Both builds returned `VERDICT_OK`. `verify_on_host.py` needed one fix: the `--spec`/`--antt` module names must carry the `.antt` suffix (`Lib.antt`, `Invariants.antt`, ...). No proof was weakened.

**Why a worker copy exists.** The original crate's `main` is a tiny constant self-check that verdict -O3 folds to `xor %eax,%eax; ret`, and the kernels are not exported, so the verified original binary cannot be driven over Track 6 data. `kernels_worker/` keeps the crate name `trillion_kernels`, the identical specs/proofs (checked byte-for-byte, `proofs_specs_identical_to_kernels` all true) and the byte-identical proved kernel functions; it only removes the crate-level `#![never_panics]` and appends an **unverified** driver (CLI, FIFO worker loop, SplitMix64 generation, chunking, scalar re-check/fold, scalar Category C loop). The timed executable is therefore a real `rattle verdict -O3` static-PIE whose proved kernels do the A/B filter+project, surrounded by unverified orchestration.

| Layer | Status |
|---|---|
| Per-tile scalar / AVX2 / AVX-512 fused filter+project (`fused_dispatch_i64`, A/B) | **Proved** (`rattle theorem` + `verdict -O3`) |
| Worker driver: generation, chunking, scalar re-check + accumulator fold, C loop, FIFO I/O | Unverified (matched to oracle empirically) |
| Python host: process pool, request dispatch, merge | Unverified |

Worker correctness: A/B/C, including unaligned Category A ranges, matched the Python oracle exactly (count, sum, min/max, digest, idx_xor); the driver's `fold_mismatch_count` was 0 in every recorded run.

---

## 4. Head-to-head at the largest measured scale (8 threads)

### Category A — repeated resident tile (logical rows)

Native C/C++/**scalar** Rust and the Rattle worker reuse **one pre-built 65,536-row in-memory tile** and loop logical indices over it. PySpark, DuckDB, Polars, and PyArrow Category A runners instead **regenerate data per chunk** from `logical % tile` (`host/lib_baselines_mt.py`, `baselines/spark_runner.py`), so their Category A times include per-chunk SplitMix64/numpy generation. Those library Category A numbers are **not** apples-to-apples with the resident-tile native/Rattle loop. Use **Category B** for that comparison.

| Engine | Largest measured scale | Seconds | **End-to-end rows/s** | **Rattle kernel-only rows/s (`kernel_ns`; filter+project compaction only — not apples-to-apples vs end-to-end native)** | Honest 1T time (end-to-end) | Honest 1T time (kernel-only) |
|---|---|---:|---:|---:|---|---|
| Rattle verdict -O3 worker — end-to-end | 100B logical | 179.356 | **5.576e8** | **2.617e9** (38.207 s kernel time) | `EXTRAPOLATED_FROM_100000000000`: 1,794 s | `EXTRAPOLATED_FROM_100000000000`: 382 s |
| C gcc -O3 -march=native | 100B logical | 30.001 | 3.333e9 | n/a (not Rattle) | `EXTRAPOLATED_FROM_100000000000`: 300 s | — |
| C clang -O3 -march=native | 100B logical | 21.998 | 4.546e9 | n/a (not Rattle) | `EXTRAPOLATED_FROM_100000000000`: 220 s | — |
| C++20 clang++ | 100B logical | 24.210 | 4.130e9 | n/a (not Rattle) | `EXTRAPOLATED_FROM_100000000000`: 242 s | — |
| scalar Rust -C opt-level=3 (no AVX-512 intrinsics) | 100B logical | 181.051 | 5.523e8 | n/a (not Rattle) | `EXTRAPOLATED_FROM_100000000000`: 1,811 s | — |
| Polars 2.2.0 | 100M logical | 2.207 | 4.531e7 | n/a (not Rattle) | `EXTRAPOLATED_FROM_100000000`: 22,068 s (6.1 h) | — |
| PyArrow 27.0.0 | 100M logical | 2.271 | 4.403e7 | n/a (not Rattle) | `EXTRAPOLATED_FROM_100000000`: 22,714 s (6.3 h) | — |
| DuckDB 2.0.1 | 100M logical | 3.657 | 2.735e7 | n/a (not Rattle) | `EXTRAPOLATED_FROM_100000000`: 36,567 s (10.2 h) | — |
| PySpark 4.0.1 local[8] (Arrow) | 100M logical | 72.713 | 1.375e6 | n/a (not Rattle) | `EXTRAPOLATED_FROM_100000000`: 727,132 s (202.0 h) | — |

### Category B — unique SplitMix64 stream

| Engine | Largest measured scale | Seconds | **End-to-end rows/s** | **Rattle kernel-only rows/s (`kernel_ns`; filter+project compaction only — not apples-to-apples vs end-to-end native)** | Honest 1T time (end-to-end) | Honest 1T time (kernel-only) |
|---|---|---:|---:|---:|---|---|
| Rattle verdict -O3 worker | 10B unique | 26.635 | **3.754e8** | **2.506e9** (3.990 s kernel time) | `EXTRAPOLATED_FROM_10000000000`: 2,663 s | `EXTRAPOLATED_FROM_10000000000`: 399 s |
| C gcc -O3 -march=native | 100B unique | 111.263 | 8.988e8 | n/a (not Rattle) | `EXTRAPOLATED_FROM_100000000000`: 1,113 s | — |
| C clang -O3 -march=native | 100B unique | 110.929 | 9.015e8 | n/a (not Rattle) | `EXTRAPOLATED_FROM_100000000000`: 1,109 s | — |
| C++20 clang++ | 100B unique | 101.337 | 9.868e8 | n/a (not Rattle) | `EXTRAPOLATED_FROM_100000000000`: 1,013 s | — |
| scalar Rust -C opt-level=3 (no AVX-512 intrinsics) | 100B unique | 103.039 | 9.705e8 | n/a (not Rattle) | `EXTRAPOLATED_FROM_100000000000`: 1,030 s | — |
| Polars 2.2.0 | 100M unique | 2.160 | 4.630e7 | n/a (not Rattle) | `EXTRAPOLATED_FROM_100000000`: 21,598 s (6.0 h) | — |
| PyArrow 27.0.0 | 100M unique | 2.141 | 4.671e7 | n/a (not Rattle) | `EXTRAPOLATED_FROM_100000000`: 21,411 s (5.9 h) | — |
| DuckDB 2.0.1 | 100M unique | 3.657 | 2.735e7 | n/a (not Rattle) | `EXTRAPOLATED_FROM_100000000`: 36,570 s (10.2 h) | — |
| PySpark 4.0.1 local[8] (Arrow) | 100M unique | 73.694 | 1.357e6 | n/a (not Rattle) | `EXTRAPOLATED_FROM_100000000`: 736,945 s (204.7 h) | — |

Rattle B at 100B: `SKIPPED_TIME_BUDGET` (estimated 266 s > 240 s budget). Rattle B figures are from 10B; native B figures are from 100B.

### Category C — CASE WHEN + NULL + 12.5% selectivity

| Engine | Largest measured scale | Seconds | **End-to-end rows/s** | **Rattle kernel-only rows/s (`kernel_ns`; filter+project compaction only — not apples-to-apples vs end-to-end native)** | Honest 1T time (end-to-end) | Honest 1T time (kernel-only) |
|---|---|---:|---:|---:|---|---|
| Rattle verdict -O3 worker (scalar unverified C path) | 100B unique | 118.880 | **8.412e8** | **none** — Category C runs an unverified scalar driver loop (not a proved kernel) | `EXTRAPOLATED_FROM_100000000000`: 1,189 s | — |
| C gcc -O3 -march=native | 100B unique | 128.630 | 7.774e8 | n/a (not Rattle) | `EXTRAPOLATED_FROM_100000000000`: 1,286 s | — |
| C clang -O3 -march=native | 100B unique | 123.664 | 8.086e8 | n/a (not Rattle) | `EXTRAPOLATED_FROM_100000000000`: 1,237 s | — |
| C++20 clang++ | 100B unique | 110.770 | 9.028e8 | n/a (not Rattle) | `EXTRAPOLATED_FROM_100000000000`: 1,108 s | — |
| scalar Rust -C opt-level=3 (no AVX-512 intrinsics) | 100B unique | 58.720 | 1.703e9 | n/a (not Rattle) | `EXTRAPOLATED_FROM_100000000000`: 587 s | — |
| Polars 2.2.0 | 100M unique | 1.366 | 7.322e7 | n/a (not Rattle) | `EXTRAPOLATED_FROM_100000000`: 13,658 s (3.8 h) | — |
| PyArrow 27.0.0 | 100M unique | 1.657 | 6.034e7 | n/a (not Rattle) | `EXTRAPOLATED_FROM_100000000`: 16,574 s (4.6 h) | — |
| DuckDB 2.0.1 | 100M unique | 6.404 | 1.561e7 | n/a (not Rattle) | `EXTRAPOLATED_FROM_100000000`: 64,042 s (17.8 h) | — |
| PySpark 4.0.1 local[8] (Arrow) | 100M unique | 112.916 | 8.856e5 | n/a (not Rattle) | `EXTRAPOLATED_FROM_100000000`: 1,129,165 s (313.7 h) | — |

Library baselines (Polars, PyArrow, DuckDB, Spark) were measured up to 100M only; their 1T figures extrapolate from 100M and include vectorized generation and the numpy digest. For those four engines, **Category B is the apples-to-apples unique-stream comparison**; Category A includes extra per-chunk generation (see above).

Aspirational 1T / 60 s needs 1.67×10¹⁰ rows/s. No engine reaches it on any category.

---

## 5. Where the Rattle worker spends its time (kernel vs driver)

| Category | Scale | Worker wall (`wall_ns`, slowest worker) | Kernel time (`kernel_ns`) | Generation (`gen_ns`) | Kernel share of wall | Outside kernel |
|---|---|---:|---:|---:|---:|---:|
| A | 10M | 0.016 s | 0.003 s | 0.001 s | 21.0% | 79.0% |
| A | 100M | 0.146 s | 0.031 s | 0.002 s | 21.5% | 78.5% |
| A | 1B | 1.733 s | 0.396 s | 0.002 s | 22.8% | 77.2% |
| A | 10B | 16.951 s | 3.794 s | 0.002 s | 22.4% | 77.6% |
| A | 100B | 179.355 s | 38.207 s | 0.002 s | 21.3% | 78.7% |
| B | 10M | 0.030 s | 0.007 s | 0.016 s | 24.2% | 75.8% |
| B | 100M | 0.305 s | 0.105 s | 0.086 s | 34.4% | 65.6% |
| B | 1B | 2.510 s | 0.413 s | 0.746 s | 16.5% | 83.5% |
| B | 10B | 26.634 s | 3.990 s | 7.774 s | 15.0% | 85.0% |
| C | 10M | 0.020 s | 0.012 s (scalar unverified) | 0.016 s | 60.6% | 39.4% |
| C | 100M | 0.144 s | 0.063 s (scalar unverified) | 0.081 s | 43.8% | 56.2% |
| C | 1B | 1.299 s | 0.536 s (scalar unverified) | 0.765 s | 41.2% | 58.8% |
| C | 10B | 11.205 s | 4.475 s (scalar unverified) | 6.727 s | 39.9% | 60.1% |
| C | 100B | 118.880 s | 49.173 s (scalar unverified) | 69.677 s | 41.4% | 58.6% |

For Category A, ~77–79% of worker wall time is outside the proved kernel: the scalar re-check + fold in `w_chunk_ab`. For Category B the outside-kernel share also includes scalar generation (`gen_ns`). For Category C the `kernel_ns` column is the unverified scalar C loop, and generation is ~59% of wall at 100B. Times are the slowest worker's internal timers (`*_max_worker`).

---

## 6. Scale ladders (8 threads, seconds / rows/s)

### Category A
| Engine | 10M | 100M | 1B | 10B | 100B |
|---|---:|---:|---:|---:|---:|
| **Rattle proved kernel (`kernel_ns`, kernel-only; not apples-to-apples vs e2e native)** | 0.003 s / 2.896e9 | 0.031 s / 3.189e9 | 0.396 s / 2.525e9 | 3.794 s / 2.635e9 | 38.207 s / 2.617e9 |
| **Rattle worker end-to-end (`wall`)** | 0.018 s / 5.572e8 | 0.146 s / 6.842e8 | 1.734 s / 5.768e8 | 16.952 s / 5.899e8 | 179.356 s / 5.576e8 |
| C gcc -O3 -march=native | 0.005 s / 1.885e9 | 0.036 s / 2.782e9 | 0.280 s / 3.566e9 | 3.325 s / 3.007e9 | 30.001 s / 3.333e9 |
| C clang -O3 -march=native | 0.003 s / 3.669e9 | 0.030 s / 3.383e9 | 0.326 s / 3.067e9 | 3.306 s / 3.025e9 | 21.998 s / 4.546e9 |
| C++20 clang++ | 0.003 s / 3.150e9 | 0.032 s / 3.139e9 | 0.319 s / 3.138e9 | 2.456 s / 4.072e9 | 24.210 s / 4.130e9 |
| scalar Rust -C opt-level=3 (no AVX-512 intrinsics) | 0.033 s / 3.077e8 | 0.206 s / 4.844e8 | 2.086 s / 4.794e8 | 19.986 s / 5.004e8 | 181.051 s / 5.523e8 |

### Category B
| Engine | 10M | 100M | 1B | 10B | 100B |
|---|---:|---:|---:|---:|---:|
| **Rattle proved kernel (`kernel_ns`, kernel-only; not apples-to-apples vs e2e native)** | 0.007 s / 1.397e9 | 0.105 s / 9.518e8 | 0.413 s / 2.420e9 | 3.990 s / 2.506e9 | SKIPPED_TIME_BUDGET |
| **Rattle worker end-to-end (`wall`)** | 0.030 s / 3.333e8 | 0.307 s / 3.261e8 | 2.511 s / 3.983e8 | 26.635 s / 3.754e8 | SKIPPED_TIME_BUDGET |
| C gcc -O3 -march=native | 0.016 s / 6.101e8 | 0.134 s / 7.452e8 | 1.263 s / 7.920e8 | 10.621 s / 9.415e8 | 111.263 s / 8.988e8 |
| C clang -O3 -march=native | 0.017 s / 6.053e8 | 0.135 s / 7.422e8 | 1.334 s / 7.496e8 | 11.814 s / 8.464e8 | 110.929 s / 9.015e8 |
| C++20 clang++ | 0.020 s / 5.003e8 | 0.133 s / 7.524e8 | 1.409 s / 7.097e8 | 11.160 s / 8.961e8 | 101.337 s / 9.868e8 |
| scalar Rust -C opt-level=3 (no AVX-512 intrinsics) | 0.013 s / 7.967e8 | 0.122 s / 8.208e8 | 1.361 s / 7.348e8 | 10.422 s / 9.595e8 | 103.039 s / 9.705e8 |

### Category C
| Engine | 10M | 100M | 1B | 10B | 100B |
|---|---:|---:|---:|---:|---:|
| **Rattle scalar unverified C loop (`kernel_ns`, unverified scalar C loop, not a proved kernel)** | 0.012 s / 8.339e8 | 0.063 s / 1.583e9 | 0.536 s / 1.866e9 | 4.475 s / 2.234e9 | 49.173 s / 2.034e9 |
| **Rattle worker end-to-end (`wall`)** | 0.020 s / 4.945e8 | 0.149 s / 6.731e8 | 1.300 s / 7.695e8 | 11.206 s / 8.924e8 | 118.880 s / 8.412e8 |
| C gcc -O3 -march=native | 0.023 s / 4.306e8 | 0.163 s / 6.125e8 | 1.371 s / 7.296e8 | 12.619 s / 7.925e8 | 128.630 s / 7.774e8 |
| C clang -O3 -march=native | 0.019 s / 5.395e8 | 0.125 s / 8.022e8 | 1.191 s / 8.393e8 | 11.773 s / 8.494e8 | 123.664 s / 8.086e8 |
| C++20 clang++ | 0.016 s / 6.420e8 | 0.140 s / 7.166e8 | 1.161 s / 8.611e8 | 11.041 s / 9.057e8 | 110.770 s / 9.028e8 |
| scalar Rust -C opt-level=3 (no AVX-512 intrinsics) | 0.009 s / 1.125e9 | 0.078 s / 1.280e9 | 0.774 s / 1.293e9 | 5.683 s / 1.760e9 | 58.720 s / 1.703e9 |

Rattle worker RSS (sum of worker high-water marks) stayed ~21–27 MB across all scales.

---

## 7. Thread scaling (rows/s)

8 cores; **16 threads is oversubscribed**. Sweep sizes: A = 100M logical, B/C = 10M unique.

### Category A
| Engine | 1 thread | 2 threads | 4 threads | 8 threads | 16 threads (oversubscribed) |
|---|---:|---:|---:|---:|---:|
| **Rattle proved AVX-512 kernel-only (`kernel_ns`; not apples-to-apples vs e2e native)** | 4.010e8 | 8.471e8 | 1.678e9 | 2.704e9 | 1.116e9 |
| **Rattle worker end-to-end** | 8.507e7 | 1.796e8 | 3.680e8 | 5.868e8 | 5.127e8 |
| C gcc -O3 -march=native | 6.034e8 | 1.160e9 | 2.402e9 | 3.654e9 | 3.781e9 |
| C clang -O3 -march=native | 6.069e8 | 1.170e9 | 2.517e9 | 3.643e9 | 4.145e9 |
| C++20 clang++ | 6.245e8 | 1.048e9 | 2.355e9 | 3.023e9 | 3.636e9 |
| scalar Rust -C opt-level=3 (no AVX-512 intrinsics) | 9.216e7 | 1.814e8 | 3.549e8 | 5.414e8 | 5.764e8 |

### Category B
| Engine | 1 thread | 2 threads | 4 threads | 8 threads | 16 threads (oversubscribed) |
|---|---:|---:|---:|---:|---:|
| **Rattle proved AVX-512 kernel-only (`kernel_ns`; not apples-to-apples vs e2e native)** | 4.442e8 | 8.864e8 | 1.645e9 | 1.946e9 | 2.417e9 |
| **Rattle worker end-to-end** | 6.529e7 | 1.290e8 | 2.371e8 | 2.912e8 | 3.949e8 |
| C gcc -O3 -march=native | 1.411e8 | 1.802e8 | 3.395e8 | 6.079e8 | 5.506e8 |
| C clang -O3 -march=native | 1.437e8 | 1.690e8 | 3.269e8 | 6.518e8 | 5.828e8 |
| C++20 clang++ | 1.411e8 | 1.721e8 | 3.368e8 | 6.240e8 | 5.290e8 |
| scalar Rust -C opt-level=3 (no AVX-512 intrinsics) | 1.546e8 | 2.614e8 | 4.538e8 | 8.172e8 | 8.722e8 |

### Category C
| Engine | 1 thread | 2 threads | 4 threads | 8 threads | 16 threads (oversubscribed) |
|---|---:|---:|---:|---:|---:|
| **Rattle worker end-to-end** | 1.318e8 | 1.704e8 | 3.054e8 | 5.982e8 | 6.081e8 |
| C gcc -O3 -march=native | 1.190e8 | 1.673e8 | 4.420e8 | 5.282e8 | 5.072e8 |
| C clang -O3 -march=native | 1.288e8 | 2.371e8 | 4.978e8 | 4.960e8 | 4.360e8 |
| C++20 clang++ | 1.283e8 | 2.563e8 | 4.846e8 | 5.886e8 | 4.604e8 |
| scalar Rust -C opt-level=3 (no AVX-512 intrinsics) | 2.238e8 | 4.778e8 | 8.493e8 | 1.288e9 | 1.285e9 |

---

## 8. PySpark and library baselines (1M / 10M / 100M, 8 host threads)

PySpark 4.0.1 `local[8]` with Arrow enabled. Spark Python workers cannot own a SparkSession, so the driver runs one stream per thread (8 concurrent streams). Each chunk is generated with vectorized numpy SplitMix64 → pandas → Spark DataFrame → Spark SQL predicate/projection with exact `DECIMAL` wrap64 arithmetic → Arrow `toPandas` survivors → numpy digest/aggregate. Times exclude Spark session startup and are best of 2 after a warmup.

**Category A tile-reuse asymmetry.** The library Category A path does **not** keep one resident compressed/columnar tile in memory and replay it. DuckDB, Polars, PyArrow (`host/lib_baselines_mt.py`) and PySpark (`baselines/spark_runner.py`) build a new chunk from `vrows = logical % tile` every iteration, so Category A for those engines includes generation overhead similar to Category B. Native/Rattle Category A does not. **Category B is the true apples-to-apples comparison** against PySpark, DuckDB, Polars, and PyArrow.

### Category A
| Engine | 1M | 10M | 100M |
|---|---:|---:|---:|
| Rattle verdict -O3 worker — end-to-end | not run | 0.018 s / 5.572e8 (kernel 2.896e9) | 0.146 s / 6.842e8 (kernel 3.189e9) |
| C gcc -O3 -march=native | not run | 0.005 s / 1.885e9 | 0.036 s / 2.782e9 |
| C clang -O3 -march=native | not run | 0.003 s / 3.669e9 | 0.030 s / 3.383e9 |
| C++20 clang++ | not run | 0.003 s / 3.150e9 | 0.032 s / 3.139e9 |
| scalar Rust -C opt-level=3 (no AVX-512 intrinsics) | not run | 0.033 s / 3.077e8 | 0.206 s / 4.844e8 |
| Polars 2.2.0 | 0.034 s / 2.929e7 | 0.245 s / 4.076e7 | 2.207 s / 4.531e7 |
| PyArrow 27.0.0 | 0.033 s / 3.011e7 | 0.261 s / 3.836e7 | 2.271 s / 4.403e7 |
| DuckDB 2.0.1 | 0.058 s / 1.723e7 | 0.399 s / 2.507e7 | 3.657 s / 2.735e7 |
| PySpark 4.0.1 local[8] (Arrow) | 1.955 s / 5.115e5 | 10.431 s / 9.587e5 | 72.713 s / 1.375e6 |

### Category B
| Engine | 1M | 10M | 100M |
|---|---:|---:|---:|
| Rattle verdict -O3 worker — end-to-end | not run | 0.030 s / 3.333e8 (kernel 1.397e9) | 0.307 s / 3.261e8 (kernel 9.518e8) |
| C gcc -O3 -march=native | not run | 0.016 s / 6.101e8 | 0.134 s / 7.452e8 |
| C clang -O3 -march=native | not run | 0.017 s / 6.053e8 | 0.135 s / 7.422e8 |
| C++20 clang++ | not run | 0.020 s / 5.003e8 | 0.133 s / 7.524e8 |
| scalar Rust -C opt-level=3 (no AVX-512 intrinsics) | not run | 0.013 s / 7.967e8 | 0.122 s / 8.208e8 |
| Polars 2.2.0 | 0.032 s / 3.086e7 | 0.262 s / 3.811e7 | 2.160 s / 4.630e7 |
| PyArrow 27.0.0 | 0.033 s / 3.043e7 | 0.230 s / 4.355e7 | 2.141 s / 4.671e7 |
| DuckDB 2.0.1 | 0.051 s / 1.947e7 | 0.379 s / 2.636e7 | 3.657 s / 2.735e7 |
| PySpark 4.0.1 local[8] (Arrow) | 0.754 s / 1.327e6 | 6.603 s / 1.514e6 | 73.694 s / 1.357e6 |

### Category C
| Engine | 1M | 10M | 100M |
|---|---:|---:|---:|
| Rattle verdict -O3 worker — end-to-end | not run | 0.020 s / 4.945e8 | 0.149 s / 6.731e8 |
| C gcc -O3 -march=native | not run | 0.023 s / 4.306e8 | 0.163 s / 6.125e8 |
| C clang -O3 -march=native | not run | 0.019 s / 5.395e8 | 0.125 s / 8.022e8 |
| C++20 clang++ | not run | 0.016 s / 6.420e8 | 0.140 s / 7.166e8 |
| scalar Rust -C opt-level=3 (no AVX-512 intrinsics) | not run | 0.009 s / 1.125e9 | 0.078 s / 1.280e9 |
| Polars 2.2.0 | 0.029 s / 3.430e7 | 0.169 s / 5.932e7 | 1.366 s / 7.322e7 |
| PyArrow 27.0.0 | 0.027 s / 3.671e7 | 0.191 s / 5.234e7 | 1.657 s / 6.034e7 |
| DuckDB 2.0.1 | 0.078 s / 1.288e7 | 0.612 s / 1.634e7 | 6.404 s / 1.561e7 |
| PySpark 4.0.1 local[8] (Arrow) | 1.287 s / 7.768e5 | 11.608 s / 8.615e5 | 112.916 s / 8.856e5 |

DuckDB / Polars / PyArrow use 8 host threads over vectorized generation, engine-internal threads set to 1 for DuckDB, unsigned columns passed as bit reinterpretation, and wrapping casts for exact wrap64.

---

## 9. Verification coverage

| Check | Result |
|---|---|
| `rattle theorem` + `rattle verdict -O3`, `kernels/` and `kernels_worker/` | `VERDICT_OK` (see §3) |
| Cross-engine parity (Rattle worker, gcc, clang, C++20, Rust, Spark, DuckDB, Polars, PyArrow) | 18 groups, 0 disagreements |
| Groups ≤10M vs Python oracle | all match |
| Rattle worker `fold_mismatch_count` | 0 everywhere |
| pytest `rattle_trillion_row/tests` | **31 passed, 0 skipped, 0 failed** (26 core + 5 `kernels_worker/` spec-lock / tamper checks) |

---

## 10. Reproducing

```bash
export RATTLE_BIN=/workspace/rattle-eval/prebuilt/x/rattle/rattle/build/rattle
python3 rattle_trillion_row/verify_on_host.py              # kernels/
python3 rattle_trillion_row/host/verify_worker_build.py    # kernels_worker/ -> results/rattle_verify_worker.json
python3 rattle_trillion_row/build.py                       # native engines (clang++ fallback when g++ is absent)
python3 rattle_trillion_row/hw_probe.py
python3 rattle_trillion_row/host/run_box_suite.py          # Rattle worker + native, sweeps + ladders
JAVA_HOME=/workspace/dqx-dev/jdk /workspace/dqx-dev/venv-spark/bin/python rattle_trillion_row/host/run_box_libs.py spark
.venv-baselines/bin/python rattle_trillion_row/host/run_box_libs.py duckdb,polars,pyarrow
python3 rattle_trillion_row/host/build_box_artifacts.py    # box_head_to_head.json/.csv, scaling_chart_box.svg
python3 rattle_trillion_row/host/build_box_report.py       # this report
python3 -m pytest rattle_trillion_row/tests
```

Artifacts: `results/box_suite_native_rattle.json`, `results/box_libs_spark.json`, `results/box_libs_duckdb_polars_pyarrow.json`, `results/box_head_to_head.json`, `results/box_head_to_head.csv`, `results/rattle_verify.json`, `results/rattle_verify_worker.json`, `results/hardware_profile.json`, `scaling_chart_box.svg`.

---

## 11. What we did not claim

- We did **not** scan 1,000,000,000,000 rows on any engine; every 1T figure is `EXTRAPOLATED_FROM_<N>`.
- Category A is a repeated resident tile for native/Rattle; its rows/s are logical, not unique, rows. PySpark/DuckDB/Polars/PyArrow Category A regenerates per chunk; **Category B** is the apples-to-apples library comparison.
- The Rattle end-to-end number is **not** the proved kernel's throughput, and the kernel-only (`kernel_ns`) number is **not** an end-to-end result. Both are reported. Kernel-only is **not** an apples-to-apples speedup against C/C++/scalar Rust wall times.
- The proved-kernel throughput counts the kernel writing compacted survivors to `out[]`; the digest/aggregate fold that follows is unverified driver code and is included in native e2e times.
- The Rust baseline is **scalar** (`rust_mt.rs`, no explicit AVX-512/AVX2 intrinsics). No unqualified “N× faster than Rust” claim is made across mismatched scopes.
- Rattle Category C is unverified scalar driver code.
- Rattle Category B at 100B was not measured (`SKIPPED_TIME_BUDGET`).
