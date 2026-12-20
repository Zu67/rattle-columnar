# Phase 1 Experimental Report: Rattle Columnar Execution Library Feasibility

**Date:** 2026-12-20  
**Hardware:** 8-core Intel Xeon x86-64 (AVX2 + full AVX-512: `avx512f/dq/cd/bw/vl/vbmi/vbmi2/vnni/vpopcntdq`, `bmi1/bmi2/popcnt/pclmulqdq`), 15 GiB RAM, Linux 6.12  
**Toolchain:** Prebuilt `rattle` binary (`/workspace/rattle-eval/prebuilt/x/rattle/rattle/build/rattle`, 112 MB), pre-verified stdlib & `checked_logic`, PyArrow 26.0.1  
**Artifacts:** `/workspace/rattle-columnar/phase1/`

---

## Executive Summary

All 6 feasibility questions were answered experimentally with compiled, formally verified, and benchmarked Rattle code:

| Question | Verdict | Key Experimental Result |
|---|---|---|
| **Q1. Arrow-compatible buffers** | **YES (100% safe, 0-copy)** | Arrow 64B-aligned value arrays (`&[i64]`, `&mut [i64]`), LSB-first null validity bitmaps (`&[u8]`), and UTF-8 string `offsets`/`data` (`&[i32]`, `&[u8]`) map directly onto safe Rattle slices with zero `unsafe` and zero deserialization. |
| **Q2. In-process FFI (`.so`)** | **YES (with verification nuance)** | Rattle natively builds C-ABI `.so` shared libraries (`#[unsafe(no_mangle)] pub extern "C" fn`, `rattle imports`, `gcc -shared -Wl,-z,nodelete`, `rattle link --unproved --image`) callable from Python `ctypes` / Rust / JVM in **88 ms** build time. Crate-level `contracts + theorem + typing` **passes** (2.30 s), but `rattle verdict --image` deliberately **refuses** exported `extern "C" fn` symbols because foreign callers cannot be proved to uphold `requires`. |
| **Q3. Persistent verified worker** | **YES (100% verdict-verified)** | Built & end-to-end `rattle verdict -O3` verified a **111 KB standalone static-PIE x86-64 ELF** persistent worker (zero glibc, zero `--unproved`, zero foreign axioms) in **4.81 s**. Note: `std::os::linux` intentionally omits `mmap` (to preserve separation logic), so pure verdict workers use `memfd` + `pread64`/`pwrite64` (or pipes). |
| **Q4. Min control + transfer overhead** | **359 ns (`.so`) / 10.5 µs (worker)** | Fused scalar Rattle `.so` (0-copy) hits **25.72 GB/s** at 128K rows (**4.6x faster** than PyArrow) and **11.36 GB/s** at 8M rows (**2.74x faster** than PyArrow). Verdict-verified persistent `memfd` worker is **8.2x faster** than PyArrow at 1K rows and **1.3x faster** at 128K rows, but `pread64`/`pwrite64` copying limits 8M rows to 2.98 GB/s. |
| **Q5. Programmatic compile + verify** | **YES (2.0 s full verdict / 88 ms `.so`)** | Direct CLI invocation from Python (`rattle_driver.py`, zero Bazel overhead) compiles + formally verifies a freshly generated kernel in **2.02–2.15 s** (core-only) or **4.81 s** (with `std`), and **rejects** buggy code in **1.16 s**. |
| **Q6. Compositional primitives** | **YES (multi-crate verified)** | Built & verified reusable library `col_primitives` (`contracts + theorem + typing` in **1.82 s**) and composed it from `col_query` (`theorem + verdict -O3` in **2.29 s**), proving caller postconditions purely from imported primitive `ensures` clauses. |

---

## Detailed Q4 Benchmark Results

Query: `SELECT (a * 3 + b) AS result FROM data WHERE a > 100 AND b IS NOT NULL AND c < 500` (20% nulls in `b`, ~16% overall selectivity, all paths verified bit-for-bit equal to PyArrow).

### Control Overhead (No-op, 0 bytes)
| Transport | min (µs) | p50 (µs) | p95 (µs) |
|---|---:|---:|---:|
| In-process `.so` (`ctypes`) | 0.334 | **0.359** | 0.636 |
| Persistent `verdict` worker (pipe ping) | 7.160 | **10.461** | 11.322 |
| Spawn-per-call `verdict` static ELF | 169.325 | **247.242** | 349.997 |

### End-to-End Filter + Project Latency & Throughput
| Batch Size | Path | min (µs) | p50 (µs) | p95 (µs) | Throughput | vs PyArrow |
|---|---|---:|---:|---:|---:|---:|
| **1K rows** (~25 KB) | **In-process Rattle `.so` (0-copy)** | 3.14 | **3.33** | 3.56 | **7.60 GB/s** | **41.0x faster** |
| | Persistent `verdict` worker (`memfd`) | 16.26 | **16.68** | 18.23 | 1.52 GB/s | **8.2x faster** |
| | Persistent `verdict` worker (pipe) | 22.87 | 24.22 | 32.38 | 1.05 GB/s | 5.6x faster |
| | Spawn-per-call `verdict` (`memfd`) | 272.82 | 352.52 | 465.68 | 0.07 GB/s | 0.39x |
| | PyArrow compute (reference) | 131.63 | 136.49 | 161.73 | 0.19 GB/s | 1.0x |
| **128K rows** (~3.25 MB) | **In-process Rattle `.so` (0-copy)** | 119.23 | **126.39** | 170.61 | **25.72 GB/s** | **4.6x faster** |
| | Persistent `verdict` worker (`memfd`) | 445.36 | **451.98** | 525.78 | 7.19 GB/s | **1.29x faster** |
| | Persistent `verdict` worker (pipe) | 1,347.39 | 1,425.26 | 1,676.61 | 2.28 GB/s | 0.41x |
| | Spawn-per-call `verdict` (`memfd`) | 2,118.89 | 2,724.62 | 3,839.22 | 1.19 GB/s | 0.21x |
| | PyArrow compute (reference) | 530.96 | 584.58 | 893.03 | 5.56 GB/s | 1.0x |
| **8M rows** (~203 MB) | **In-process Rattle `.so` (0-copy)** | 17,580 | **17,880** | 21,134 | **11.36 GB/s** | **2.74x faster** |
| | Persistent `verdict` worker (`memfd`) | 67,646 | 68,267 | 75,513 | 2.98 GB/s | 0.72x |
| | Persistent `verdict` worker (pipe) | 135,623 | 142,995 | 161,292 | 1.42 GB/s | 0.34x |
| | Spawn-per-call `verdict` (`memfd`) | 185,106 | 192,907 | 233,487 | 1.05 GB/s | 0.25x |
| | PyArrow compute (reference) | 48,252 | 48,995 | 53,400 | 4.15 GB/s | 1.0x |

---

## Key Architectural Findings & Recommendations for Phase 2

1. **Dual-Target Execution Architecture (Best of Both Worlds):**
   - **Target 1 — In-Process `.so` Library (`rattle_exports` + `rattle_join` + crate-level `contracts/theorem/typing`):** Zero-copy PyArrow/Rust/JVM interop with **359 ns** call overhead and **11–26 GB/s** scalar throughput. Phase 1 kernels (`arrow_kernel`, `col_primitives`, `col_query`) are verified at **Level 3** MIR crate level (`#[total]`, `#[never_panics]`, memory safety, slice/count bounds; `col_primitives`/`col_query` use one-sided specs), with unverified `-O3` codegen/linking (`rattle link --unproved --image`) and an unverified C-ABI caller boundary. (Phase 2 later adds a Level 5 equality functional correctness spec for `col_fused_filter_project_i64` in `col_lib`, while `fused_encoded` and outer worker loops remain Level 3.)
   - **Target 2 — Standalone `rattle verdict -O3` Static ELF Worker (with `--processor x86-64-v4+vbmi2+vnni+vpopcntdq`):** 100% end-to-end formally verified machine code including **proved AVX-512 `asm fn`** kernels! Best suited for L3-tiled streaming or fused **decompress/decode + filter + project** pipelines where input is compressed (dramatically shrinking `pread64`/pipe bytes so the worker beats even uncompressed in-memory baselines).
2. **Proof Ergonomics Discovered:**
   - Pure Rust syntax in `.rt` files; loop invariants + decreasing measures live cleanly in `proofs/Invariants.antt`.
   - `pub from Rattle.core.specs.Lemmas.Auto use auto as default_tactic` discharges almost all arithmetic, bounds, and contract-composition goals automatically.
   - Rattle enforces safe numeric conversions (no silent wrapping `u64 as i64` in proved code — use `i64::from_le_bytes` / `to_le_bytes` or `wrapping_*`), and requires `#[unconfined]` on IO functions.
   - `ghost { from ... use ... };` takes one import per block.

## Phase 1 Saved Artifacts
- `rattle_driver.py` — Reusable programmatic Python compiler/verifier/`.so` builder
- `arrow_kernel.rt` + `arrow_kernel_invariants.antt` + `out_arrow_kernel_so/libarrow_kernel.so`
- `verified_worker.rt` + `verified_worker_invariants.antt` + `out_verified_worker/verified_worker`
- `col_primitives.rt` + `col_query.rt` (Q6 multi-crate compositional verification)
- `bench_q4_transport.py` + `q4_results.json` + `q5_q6_results.json`
