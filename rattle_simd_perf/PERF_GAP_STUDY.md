# AVX-512 Rattle Performance Gap Study (rattle_simd_perf)

## Executive Summary

Starting from the Milestone G2-B verified baseline (L0, commit 5fde5f8), we systematically isolated four optimization levers—**verified operation fusion (L1)**, **eliminating per-tile function-call boundaries (L2)**, **hoisted register reuse (L3)**, and **multi-tile / 16-lane ZMM execution (L4)**—and swept batch/tile sizes B in {8, 16, 64, 256, 1024} on N = 1,000,000 rows across selectivities 1%, 10%, 50%, and 90%.

Every Rattle variant preserves **100% Level-5 functional equality** to the pure-Rattle scalar specification, passes **rattle theorem** and **rattle verdict -O3** (full machine-code verification), uses **0 forbidden tokens** (unsafe, std::arch, asm!, axiom, admit, etc.), has **0 RattleAssembly imports** in the pure-Rattle consumer binary (perf_worker), rejects **5/5 adversarial mutations**, and produces **100% exact ordered SHA-256 output matches** against NumPy and C on all **112 benchmark cells** and **160 runtime boundary tests**.

### Headline Results vs. Fastest Equivalent Branchless C AVX-512 (N = 1,000,000, 15 rotated samples)

All ratios below are computed strictly against the **fastest** equivalent branchless C AVX-512 variant (gcc -O3 -march=native, choosing the minimum median across 8-lane, 2x8-lane, 4x8-lane for i64, and 8-lane, 16-lane, 2x16-lane for i32) in the same rotated run.

| Type | Selectivity | L0 G2-B Baseline (ms) | Best Verified Rattle (ms) | Fastest Branchless C AVX-512 (ms) | L0 / Fastest C | **Best Rattle / Fastest C** | **L0 -> Best Speedup** | **Gap Closed** |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| i64 | 1% | 0.5300 | **0.3070** (L4-u2) | 0.2901 (c_u4) | 1.827x | **1.058x** | **1.73x** | **93.0%** |
| i64 | 10% | 0.5299 | **0.3382** (L3) | 0.2910 (c_u4) | 1.821x | **1.162x** | **1.57x** | **80.2%** |
| i64 | 50% | 0.7649 | **0.4638** (L2) | 0.4119 (c_u4) | 1.857x | **1.126x** | **1.65x** | **85.3%** |
| i64 | 90% | 0.6770 | **0.5697** (L2) | 0.5433 (c_u2) | 1.246x | **1.049x** | **1.19x** | **80.3%** |
| i32 | 1% | 0.3814 | **0.1502** (L4-16) | 0.1296 (c_16) | 2.943x | **1.160x** | **2.54x** | **91.8%** |
| i32 | 10% | 0.3884 | **0.1647** (L4-16) | 0.1416 (c_16) | 2.743x | **1.164x** | **2.36x** | **90.6%** |
| i32 | 50% | 0.4097 | **0.2250** (L3-8) | 0.2071 (c_u2_16) | 1.978x | **1.086x** | **1.82x** | **91.2%** |
| i32 | 90% | 0.4572 | **0.2864** (L3-8) | 0.2749 (c_8) | 1.663x | **1.042x** | **1.60x** | **93.7%** |

- **i64:** Closed **80.2%-93.0%** of the G2-B gap, bringing verified Rattle from **1.25x-1.86x** down to **1.05x-1.16x** of the fastest unrolled branchless C AVX-512 (and **1.16x-1.62x faster** than branchless C scalar across 1%-50%, tying within 1% at 90%).
- **i32:** Closed **90.6%-93.7%** of the G2-B gap, bringing verified Rattle from **1.66x-2.94x** down to **1.04x-1.16x** of the fastest branchless C AVX-512 (and **1.71x-2.96x faster** than branchless C scalar).

---

## Phase 1: Disassembly & Bottleneck Forensics of G2-B Baseline (5fde5f8)

Side-by-side objdump -d comparison of G2-B's batch_filter_gt_{i64,i32} against GCC -O3 -march=native c_avx512_branchless_{i64,i32_16} identified six concrete sources of per-tile overhead:

| Overhead Source | G2-B Baseline (L0) | Fastest C AVX-512 | Impact |
|---|---:|---:|---|
| Hot-loop instructions per 8 rows | **~39 insns** (loop + 2 wrappers + 2 asm bodies) | **10 insns** (i64), **5 insns** (i32 16L) | ~3.9x-7.8x instruction inflation |
| Non-inlined calls per 8 rows | **2 calls** (v_cmp_gt_* + v_compress_*) + 2 tail jmps | **0** | Call/ret & ABI boundary every 8 rows |
| Stack spills ((%rsp)) per tile | **5 stack ops** + stack thresh_tile reload | **0** | Unnecessary L1 stack traffic |
| Input tile memory loads | **2x** (loaded in v_cmp_gt_*, reloaded in v_compress_*) | **1x** | Redundant load per tile |
| vzeroupper inside hot loop | **2 per tile** (on exit from each asm fn) | **0** (once at function exit) | Upper-ZMM transition overhead every 8 rows |
| i32 SIMD lane width | **8-lane YMM** (256-bit) | **16-lane ZMM** (512-bit) | 2x fewer rows per iteration on i32 |

---

## Phase 2: Controlled Ablation Ladder (L0 -> L1 -> L2 -> L3 -> L4)

Each lever is isolated one step at a time inside rattle_simd_perf/src/lib.rt and consumed by pure-Rattle perf_worker:

- **L0 (G2-B Baseline):** Composed rattle_simd_lib::v_cmp_gt_* + rattle_simd_compress::v_compress_* (8-row tiles).
- **L1 (Verified Operation Fusion, also B=8):** Single fused v_filter_gt_tile8_{i64,i32} keeping vector & mask live in ZMM/k-registers (cuts calls 2->1, eliminates double input load and intermediate mask ABI round-trip).
- **L2 (Eliminate Call Boundaries):** Verified loop v_filter_gt_loop_nobcast_{i64,i32_8} (0 calls, 0 stack spills, 0 vzeroupper in loop), deliberately keeping vpbroadcast{q,d} inside the loop to isolate call elimination from register reuse.
- **L3 (Register Reuse):** Verified loop v_filter_gt_loop_{i64,i32_8} hoisting vpbroadcast{q,d} zmm1 r8 outside the loop so zmm1 is reused across all tiles (**10 insns / 8 rows** on i64, matching C's hot-loop instruction count).
- **L4 (Multi-Tile & 16-Lane ZMM):**
  - i64: 2x8-lane (v_filter_gt_loop_u2_i64, 18 insns / 16 rows) and 4x8-lane (v_filter_gt_loop_u4_i64, 34 insns / 32 rows) verified unrolled loops.
  - i32: 16-lane ZMM (v_filter_gt_loop_i32_16, **10 insns / 16 rows = 5.0 insns / 8 rows**) and 2x16-lane ZMM (v_filter_gt_loop_u2_i32_16, 18 insns / 32 rows = 4.5 insns / 8 rows).

### i64 Ablation Ladder (N = 1,000,000, median ms)

| Variant | Hot-Loop Insns (per 8 rows) | Calls / Stack / Bcast-in-loop | 1% (ms) | 10% (ms) | 50% (ms) | 90% (ms) | 10% Ratio vs Fastest C |
|---|---:|---|---:|---:|---:|---:|---:|
| rattle_l0 (G2-B) | ~39 (39.0) | 2 / 5 / yes | 0.5300 | 0.5299 | 0.7649 | 0.6770 | 1.821x |
| rattle_l1_b8 (Fusion) | 12 + loop | 1 / yes / yes | 0.4330 | 0.4508 | 0.6165 | 0.6285 | 1.549x |
| rattle_l2_nobcast (No Calls) | 11 (11.0) | 0 / 0 / 1 | 0.3256 | 0.3559 | **0.4638** | **0.5697** | 1.223x |
| rattle_l3_loop (+Reg Reuse) | 10 (10.0) | 0 / 0 / 0 (hoisted) | 0.3136 | **0.3382** | 0.4685 | 0.5785 | **1.162x** |
| rattle_l4_u2 (2x8 Multi-Tile) | 18 (9.0) | 0 / 0 / 0 (hoisted) | **0.3070** | 0.3444 | 0.4733 | 0.5760 | 1.184x |
| rattle_l4_u4 (4x8 Multi-Tile) | 34 (8.5) | 0 / 0 / 0 (hoisted) | 0.3177 | 0.3593 | 0.4746 | 0.5739 | 1.235x |
| c_avx512_8 (C 8L) | 10 (10.0) | 0 / 0 / 0 (hoisted) | 0.3277 | 0.3050 | 0.4131 | 0.5528 | 1.048x |
| c_avx512_u2 (C 2x8L) | 16 (8.0) | 0 / 0 / 0 (hoisted) | 0.3216 | 0.3027 | 0.4126 | **0.5433** | 1.040x |
| c_avx512_u4 (C 4x8L) | 28 (7.0) | 0 / 0 / 0 (hoisted) | **0.2901** | **0.2910** | **0.4119** | 0.5503 | 1.000x |
| c_scalar_branchless | 9 (scalar) | 0 / 0 / n/a | 0.4975 | 0.4850 | 0.5369 | 0.5763 | 1.667x |

### i32 Ablation Ladder (N = 1,000,000, median ms)

| Variant | Hot-Loop Insns (per 8 rows) | Calls / Stack / Bcast-in-loop | 1% (ms) | 10% (ms) | 50% (ms) | 90% (ms) | 10% Ratio vs Fastest C |
|---|---:|---|---:|---:|---:|---:|---:|
| rattle_l0 (G2-B 8L YMM) | ~39 (39.0) | 2 / 5 / yes | 0.3814 | 0.3884 | 0.4097 | 0.4572 | 2.743x |
| rattle_l1_b8 (Fusion 8L) | 22 + loop | 1 / yes / yes | 0.2964 | 0.3110 | 0.3263 | 0.3857 | 2.196x |
| rattle_l2_nobcast_8 (No Calls 8L) | 13 (13.0) | 0 / 0 / 1 | 0.2364 | 0.2345 | 0.2407 | 0.2960 | 1.656x |
| rattle_l3_loop_8 (+Reg Reuse 8L) | 12 (12.0) | 0 / 0 / 0 (hoisted) | 0.2018 | 0.2040 | **0.2250** | **0.2864** | 1.441x |
| rattle_l4_16 (16L ZMM) | 10 (5.0) | 0 / 0 / 0 (hoisted) | **0.1502** | **0.1647** | 0.2864 | 0.3160 | **1.163x** |
| rattle_l4_u2_16 (2x16L ZMM) | 18 (4.5) | 0 / 0 / 0 (hoisted) | 0.1504 | 0.1666 | 0.2814 | 0.3171 | 1.177x |
| c_avx512_8 (C 8L YMM) | 10 (10.0) | 0 / 0 / 0 (hoisted) | 0.1830 | 0.1763 | 0.2195 | **0.2749** | 1.245x |
| c_avx512_16 (C 16L ZMM) | 10 (5.0) | 0 / 0 / 0 (hoisted) | **0.1296** | **0.1416** | 0.2075 | 0.2811 | 1.000x |
| c_avx512_u2_16 (C 2x16L ZMM) | 17 (4.25) | 0 / 0 / 0 (hoisted) | 0.1311 | 0.1436 | **0.2071** | 0.2842 | 1.014x |
| c_scalar_branchless | 9 (scalar) | 0 / 0 / n/a | 0.4444 | 0.4340 | 0.4523 | 0.4903 | 3.065x |

### Marginal Lever Attribution Summary (at 10% Selectivity)

- **i64 (total gap = 0.5299 - 0.2910 = 0.2389 ms):**
  1. **Operation Fusion (L0 -> L1):** -0.0791 ms (**33.1%** of gap closed).
  2. **Eliminate Call Boundaries (L1 -> L2):** -0.0949 ms (**+39.7%** of gap closed; cumulative 72.8%).
  3. **Register Reuse (L2 -> L3):** -0.0177 ms (**+7.4%** of gap closed; cumulative **80.2%**).
  4. **Multi-Tile Unrolling (L3 -> L4):** +0.0062 ms at 10% (-0.0066 ms at 1% where L4-u2 reaches **93.0%** of gap closed); past L3, i64 is memory-bandwidth / store-forwarding bound, matching C's flat unroll curve.
- **i32 (total gap = 0.3884 - 0.1416 = 0.2468 ms):**
  1. **Operation Fusion (L0 -> L1):** -0.0774 ms (**31.4%** of gap closed).
  2. **Eliminate Call Boundaries (L1 -> L2):** -0.0765 ms (**+31.0%**; cumulative 62.4%).
  3. **Register Reuse (L2 -> L3):** -0.0305 ms (**+12.4%**; cumulative 74.7%).
  4. **16-Lane ZMM Width (L3-8 -> L4-16):** -0.0393 ms (**+15.9%**; cumulative **90.6%**).

---

## Phase 3: Batch / Tile Size Sweep (B in {8, 16, 64, 256, 1024} rows)

We benchmarked verified chunked execution via general-purpose filter_chunked_i64(..., chunk_tiles) (calling v_filter_gt_loop_i64 on B = 8 * chunk_tiles rows per call) and filter_chunked_i32(..., chunk_tiles16) (calling v_filter_gt_loop_i32_16 on B = 16 * chunk_tiles16 rows per call), with B = 8 using filter_l1_tile8_*.

| Batch Size B | i64 1% (ms) | i64 10% (ms) | i64 50% (ms) | i64 90% (ms) | i32 1% (ms) | i32 10% (ms) | i32 50% (ms) | i32 90% (ms) | Proof Complexity |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| **8** (L1) | 0.4330 | 0.4508 | 0.6165 | 0.6285 | 0.2964 | 0.3110 | 0.3263 | 0.3857 | O(1) single tile |
| **16** | 0.3792 | 0.4149 | 0.5515 | 0.5838 | 0.2073 | 0.2225 | 0.2548 | 0.3195 | O(1) inductive loop |
| **64** | 0.3202 | 0.3607 | 0.4792 | 0.5932 | 0.1492 | 0.1687 | 0.2395 | 0.3202 | O(1) inductive loop |
| **256** | 0.3271 | **0.3272** | **0.4655** | 0.5735 | **0.1471** | 0.1636 | 0.2783 | 0.3175 | O(1) inductive loop |
| **1024** | **0.3136** | 0.3361 | 0.4713 | **0.5719** | 0.1491 | **0.1612** | 0.2832 | **0.3128** | O(1) inductive loop |
| **Full N** | 0.3136 | 0.3382 | 0.4685 | 0.5785 | 0.1502 | 0.1647 | 0.2864 | 0.3160 | O(1) inductive loop |

### Proof Scaling Analysis
- **Inductive chunked loops achieve O(1) verification time in B:** Rather than unrolling 64/256/1024 rows into straight-line assembly (which would grow proof obligations with B), v_filter_gt_loop_* and filter_chunked_* use inductive loop invariants parameterized by runtime chunk_tiles.
- Exact verification wall times (8 threads):
  - rattle_simd_perf (all 10 primitives): rattle theorem **4.59 s**, total **5.93 s**.
  - perf_worker (all 14 pure-Rattle functions): rattle theorem **3.39 s**, rattle verdict -O3 **2.29 s**, total **5.70 s**.
- **Operational takeaway:** Call-boundary and broadcast amortization is **>95% complete by B = 64-256 rows**, and B = 1024 matches full-column B = N throughput—ideal for vectorized columnar engines (Arrow/DataFusion/DuckDB batch sizes of 1024-4096 rows) with zero proof-time penalty.

---

## Root-Cause Analysis of the Remaining ~4%-16% Gap

Two concrete factors account for the entire remaining ~4%-16% delta between our best verified Rattle kernels and fastest C AVX-512:

1. **Register-to-register vpcompress + unmasked vmovdqu vs. hardware masked memory-destination vpcompress:**
   - GCC emits masked memory-destination vpcompress{q,d} %zmm0,(%rsi,%rax,{8,4}){%k1} (mem_dest_vpcompress=true), which writes **only** the popcnt(k1) matching lanes to memory.
   - Rattle's RattleAssembly.Mnemonics currently models only register-to-register vpcompress{q,d} zmm2 k1 zmm0 followed by an unmasked full-width vmovdqu{64,32} store (writing all 64 bytes on every tile).
   - This directly explains the i32 selectivity crossover: at **1%-10%**, 16-lane ZMM (0.150-0.165 ms) dominates 8-lane YMM (0.202-0.204 ms), whereas at **50%-90%**, consecutive overlapping unmasked 64-byte stores trigger store-forwarding / split-cache-line stalls, allowing 8-lane YMM (0.225-0.286 ms) to outperform 16-lane ZMM (0.286-0.316 ms). Adding masked memory-destination vpcompress{q,d} to RattleAssembly.Mnemonics is a single-instruction ISA model extension that would eliminate this remaining store hazard.
2. **Out-of-process memfd IPC overhead:**
   - perf_worker is timed across a 24-byte stdin/stdout pipe RPC (~10-15 us round-trip), whereas C baselines are invoked in-process via ctypes (~0.3 us). At i32 1%-10% (~150 us total), pipe IPC alone accounts for ~7%-10% of the measured wall time.

---

## Verification, Provenance & Reproducibility

- **Frozen-crate invariance:** 0 lines diff in rattle_simd_lib/ (48173096) and rattle_simd_compress/ (5fde5f83).
- **Static & mutation audit:** 0 forbidden tokens; 0 RattleAssembly imports in bench/worker/; 5/5 adversarial mutations rejected; 160/160 boundary/property tests passed; scalar_only_verified=true.
- **Binary SHA-256 provenance** (from rattle_simd_perf/bench/results/perf_gap_results.json):
  - perf_worker: 4aa123ad2708259d01105a1b6007538b505ffadce9b87bf5c1961b5c9eae28a9
  - libc_perf_avx512.so: a28e7068f50a5ad8f0e1adc44762cc51be0f208c487aed2cdf949c2b0b6226b5
  - libc_perf_scalar.so: ec7a799a968757e636959cc9972ddd78c1496ccf3face4b4feff9a18ff3452ef

### Repro Commands

    # Full verification, static audit, 160 runtime tests, and 5 adversarial mutations
    python3 rattle_simd_perf/verify_simd_perf.py --mutations

    # Controlled rotated benchmark + objdump attribution (N=1,000,000, 15 iters)
    python3 rattle_simd_perf/bench/bench_perf_gap.py --iters 15 --warmup 3 --out /tmp/perf_audit.json
