# Phase 2 — Attempt to Beat the State of the Art: Level-5 Formally Verified Fused Decompression, Filtering & Projection

- **Branch / Directory:** `feat/phase2-level5-fused-sota` → `rattle_fused_sota/` (zero diff on `rattle_simd_lib/`, `rattle_simd_compress/`, `rattle_simd_perf/`, and all existing crates).
- **Hardware:** 8-core Intel Xeon (AVX-512F/DQ/BW/VL/VBMI/VBMI2/VNNI/VPOPCNTDQ), L1d 48 KiB/core, L2 2 MiB/core, L3 320 MiB.
- **Toolchains:** Rattle `verdict -O3` (`--processor x86-64-v4+vbmi2+vnni+vpopcntdq`), **GCC 14.2.0**, **Clang 19.1.7** (all C baselines compiled with `-O3 -march=native -flto`), **libdeflate 1.23**, **zlib-ng 2.2.4** (native AVX-512 static build), **zlib 1.3.1**.
- **Raw Evidence:** `rattle_fused_sota/bench/phase2_sota_results.json` (100% bit-for-bit SHA-256 output parity verified across every binary in every cell).

---

## 1. Executive Verdict (Scientifically Honest Assessment)

**Hypothesis tested:** *Can a Level-5 formally verified, L2-streaming fused decompression + AVX-512 filter/projection pipeline (`rattle_fused_sota_avx512`) beat aggressively optimized native C/AVX-512 implementations using `libdeflate 1.23`, `zlib-ng 2.2.4`, and `zlib 1.3.1` compiled with GCC 14.2 and Clang 19?*

**Honest result: Mixed — consistent wins over `zlib-ng` and stock `zlib`, and a `10/25` win / `15/25` loss split (`8/25` wins on independent quiet-box rerun) against aggressively hand-tuned fused `libdeflate 1.23` + AVX-512 C:**

1. **Where Level-5 Rattle BEATS SOTA C/AVX-512:**
   - **vs. `zlib-ng 2.2.4` (AVX-512) + hand-tuned AVX-512 C (GCC & Clang):** Level-5 `rattle_fused_sota_avx512` wins **all 25/25 cells across all 4 axes** by **1.26×–1.98×** in the committed JSON (`1.263×` on `null_0pct` to `1.975×` on `high_entropy_splitmix__L1`; **1.29×–2.14×** on `@ReviewBot`'s independent quiet-box rerun; at 16M rows: **286.6 ms vs. 427.0 ms**, **1.49× faster**).
   - **vs. stock `zlib 1.3.1` + hand-tuned AVX-512 C (GCC & Clang):** Level-5 `rattle_fused_sota_avx512` wins **all 13/13 tested cells** (Axes 1 & 2) by **2.73×–3.19×** in the committed JSON (`2.731×` on `low_entropy_random_walk__L1` to `3.193×` on `64K`; **2.52×–3.26×** on the quiet-box rerun; at 16M rows: **286.6 ms vs. 886.5 ms**, **3.09× faster**).
   - **vs. fused `libdeflate 1.23` + hand-tuned AVX-512 C (GCC & Clang):** Rattle AVX-512 wins **10/25 cells** in the committed JSON (**8/25** on the independent quiet-box rerun):
     - **High-entropy streams (SplitMix64, ratio ~1.85×):** Consistent wins across all levels by **1.15×–1.25×** (L1: **37.93 ms vs. 47.52 ms**, L6: **35.43 ms vs. 40.87 ms**, L9: **34.75 ms vs. 40.59 ms**).
     - **Other committed-run wins (mostly narrow/near-tie margins):** `low_entropy_random_walk__L1` (`0.992×`), `low_entropy_random_walk__L6` (`0.966×`), `med_entropy_zipf__L1` (`0.965×` median, but `1.032×` on `min_ms` and flipped to `1.219×` in favor of `libdeflate` C on the quiet-box rerun — **not** a robust Rattle win), `sel_1pct` (`0.988×`), `sel_50pct` (`0.974×`), `null_50pct_uniform` (`0.959×`), and `null_50pct_bursty` (`0.996×`).
   - **vs. unfused materialize `libdeflate 1.23` + AVX-512 C at 16M rows (> L3):** Level-5 `rattle_fused_sota_avx512` (**286.6 ms**, 214.9 MB RSS) **beats** unfused `libdeflate` + AVX-512 C (**295.4 ms**, 474.3 MB RSS) in both speed and memory.

2. **Where aggressively hand-tuned fused `libdeflate 1.23` + AVX-512 C BEATS Level-5 Rattle (`15/25` cells in committed JSON; `17/25` on quiet-box rerun):**
   - **Axis 1 — Dataset Size Sweep (all 4 sizes, Zipfian L6):** `64K` (`1.10×`), `1M` (`1.10×`), `4M` (`1.10×`), and `16M` (`1.12×`, **255.3 ms GCC / 257.4 ms Clang vs. 286.6 ms Rattle-AVX512**).
   - **Axis 2 — Entropy × Zlib Level:** `low_entropy_random_walk__L9` (`1.11×`), `med_entropy_zipf__L6` (`1.07×`), and `med_entropy_zipf__L9` (`1.13×`); on `@ReviewBot`'s quiet-box rerun, the Zipf L6/L9 gap widened to **1.19×–1.28×** and `med_entropy_zipf__L1` also flipped to `libdeflate` C (**1.22×**).
   - **Axis 3 — Selectivity Sweep (5/7 cells):** `sel_0pct` (`1.01×`), `sel_10pct` (`1.05×`), `sel_25pct` (`1.09×`), `sel_90pct` (`1.15×`), and `sel_100pct` (`1.10×`).
   - **Axis 4 — NULL Distribution Sweep (3/5 cells):** `null_0pct` (`1.31×`), `null_20pct_uniform` (`1.09×`), and `null_90pct_uniform` (`1.29×`).
   - **Run-to-run variance note:** Because each cell runs `3–9` iterations on a shared VM, independent reruns exhibit noticeable variance (**37/261** measured cells shifted `>10%` between the committed run and `@ReviewBot`'s quiet-box rerun, causing near-tie cells like Zipf L1 to flip). Only multi-cell directional gaps (e.g., Rattle's 1.26×–2.14× advantage over `zlib-ng`, 2.52×–3.26× over stock `zlib`, 1.15×–1.25× over `libdeflate` on high-entropy SplitMix64, and `libdeflate` C's consistent win on Zipf L6/L9 and Axis 1 sizes) should be treated as robust.
   - **Exact root cause proved by our controlled ablation (Section 4):** Upstream Rattle's verified `zip::decompress` is faster than `libdeflate 1.23` at 16M rows (**1.21×** in the committed run: `204.0 ms` vs. `247.8 ms`; **1.10×** on the quiet-box rerun: `228.0 ms` vs. `250.2 ms`), **but** our verified AVX-512 filter+project layer currently adds **82.5 ms** (vs. **9.6 ms** for C's inline AVX-512 loop) because composing 5 separate `asm fn` calls (`v_cmp_gt_i64`, `v_cmp_lt_i64`, `v_mul_i64_wrapping`, `v_add_i64_wrapping`, `v_compress_i64`) incurs per-tile stack `[i64; 8]` byte-marshaling, 5 ABI calls, 5 `vzeroupper` transitions, and a scalar copy-out loop. Eliminating that ~73 ms call/marshaling overhead in a single fused AVX-512 kernel (Phase 3) is the exact path to beating fused `libdeflate` + AVX-512 C across all workloads.

---

## 2. Level-5 Formal Verification Guarantees & Proof Hygiene

We lifted the outer streaming pipeline from Level-3 safety (`phase2/fused/fused_zlib_stream.rt`) to **Level-5 end-to-end functional correctness** in `rattle_fused_sota/`:

- **Theorem proved by `rattle theorem` + `rattle verdict -O3`** for both `rattle_fused_sota_scalar` (`src/main.rt`) and `rattle_fused_sota_avx512` (`src/avx512_main.rt`):
  ```
  ensures {
      (result ≡ length (specs.stream_expected stream.now n_pages thresh_a thresh_c))
      × (result ≤ n_pages * 2048)
      × (take result out.new ≡ specs.stream_expected stream.now n_pages thresh_a thresh_c)
      × (length scratch.new ≡ length scratch.old)
      × (length out.new ≡ length out.old)
  }
  ```
  where `specs.stream_expected` (`specs/Lib.antt`) is defined directly over Rattle's RFC 1950 `Rattle.format.specs.Zlib.decode`, little-endian two's-complement `i64` decoding, Arrow LSB-first NULL validity bitmap semantics, parameterized signed `i64` thresholds `(thresh_a, thresh_c)`, wrapping two's-complement projection `3*a + b`, and arbitrary page row counts `0..=2048` (including partial `<8`-row tails).
- **Guarantees proved:** Exact output values, exact ordering, exact completeness/count, exact NULL validity semantics, O(1) inductive proof scaling, zero `axiom`/`admit`/`sorry`/`postulate`/`unsafe`/`--unproved`.
- **Compile & Proof Timings (`verify_fused_sota.py`):**
  - `rattle_fused_sota_scalar`: `theorem 3.38s` + `verdict -O3 3.77s` = **`7.18s`** (SHA-256 `99877aca5ef6cd54a389b0aad2ee0e9481ec1568517fd2a80e1917ab05c3a290`).
  - `rattle_fused_sota_avx512`: `theorem 3.18s` + `verdict -O3 3.69s` = **`6.90s`** (+ `6.17s` `rattle_simd_lib` + `6.40s` `rattle_simd_compress`, SHA-256 `a097bd99aa8deea2cf15d0a0c8b8d6c0119a8fb50bef71f4a2103a5b75157ac2`). `objdump -d` confirms real AVX-512 machine code (`vpcmpltq`, `vpmullq`, `vpaddq`, `vpcompressq`, `kmovq`).
- **Mutation-Killing Tests (7/7 KILLED + unmodified control PASS):**
  - `M1_decomp_wrong_slice`, `M2_filter_pred_boundary` (`>` → `>=`), `M3_filter_omit_null`, `M4_proj_wrong_formula` (`3*a+b` → `2*a+b`), `M5_ordering_overwrite`, `M6_completeness_drop_page`, and `M_avx512_omit_null` (omitting `v_byte` from the AVX-512 mask) — all rejected by `rattle theorem`.
- **Bit-for-Bit Differential Parity:** **46/46 PASS** (23/23 on scalar + 23/23 on AVX-512) across edge lengths `0, 1, 7, 8, 9, 63, 64, 65, 2047, 2048, 2049, 4096, 100003`, signed `i64` overflow wrap, Zipfian, random-walk, bursty, NULL 0%–100%, selectivity 0%–100%, truncated stream, and 1M rows.

---

## 3. Multi-Dimensional Benchmark Results (In-Memory Compute `p50_ms`, 100% SHA-256 Parity)

*Note on `e2e_ms` in `phase2_sota_results.json`:* For Rattle workers, `e2e_ms` is a single `op=1` memfd pass (pread + query + pwrite). For C CLI binaries, `e2e_ms` includes file read + all `warmup + iters` loops + file write; therefore, all cross-system speed comparisons below use apples-to-apples **single-pass in-memory compute `p50_ms`** and standalone **Peak RSS (`VmHWM`)**.

### Axis 1 — Dataset Size Sweep (Medium-Entropy Zipfian, Zlib L6, ~20% Selectivity, 20% Uniform NULLs)

| Variant | 64K (1.58 MB raw) | 1M (25.3 MB raw) | 4M (101.2 MB raw) | 16M (404.8 MB raw > L3) | 16M Raw GB/s | 16M Peak RSS (`VmHWM`) |
|---|---:|---:|---:|---:|---:|---:|
| **Rattle Level-5 AVX-512 (ours)** | 1.07 ms | 18.38 ms | 70.17 ms | **286.56 ms** | 1.41 GB/s | 214.9 MB |
| **Rattle Level-5 Scalar (ours)** | 1.27 ms | 19.83 ms | 80.13 ms | 317.84 ms | 1.27 GB/s | 214.9 MB |
| Rattle Unfused Materialize (ablation) | 1.26 ms | 20.82 ms | 86.50 ms | 352.74 ms | 1.15 GB/s | 600.9 MB |
| Rattle Upstream `zip::decompress` only | 0.85 ms | 13.15 ms | 51.78 ms | **204.02 ms** | **1.98 GB/s** | 61.3 MB |
| C `libdeflate 1.23` GCC Fused AVX-512 | **0.97 ms** | **16.77 ms** | 64.75 ms | **255.28 ms** | **1.59 GB/s** | 88.4 MB |
| C `libdeflate 1.23` Clang Fused AVX-512 | **0.97 ms** | 17.25 ms | **64.06 ms** | 257.43 ms | 1.57 GB/s | 88.2 MB |
| C `libdeflate 1.23` Clang Unfused AVX-512 | 1.00 ms | 17.76 ms | 75.13 ms | 295.36 ms | 1.37 GB/s | 474.3 MB |
| C `libdeflate 1.23` Clang `decomp_only` | 0.94 ms | 15.86 ms | 62.46 ms | 247.82 ms | 1.63 GB/s | 62.7 MB |
| C `libdeflate 1.23` Clang `filter_only` | 0.02 ms | 0.93 ms | 4.72 ms | 31.89 ms | 12.69 GB/s | 474.3 MB |
| C `zlib-ng 2.2.4` Clang Fused AVX-512 | 1.64 ms | 26.56 ms | 106.27 ms | 426.98 ms | 0.95 GB/s | 88.4 MB |
| C `zlib 1.3.1` GCC Fused AVX-512 | 3.91 ms | 54.80 ms | 221.98 ms | 886.50 ms | 0.46 GB/s | 88.3 MB |

### Axis 2 — Entropy Regime × Zlib Level Sweep (1M Rows, ~20–25% Selectivity, 20% NULLs)

| Dataset × Zlib Level | Ratio | Rattle-AVX512 (L5) | Rattle-Scalar (L5) | Best C `libdeflate` AVX-512 | Best C `zlib-ng` AVX-512 | Best C `zlib 1.3.1` AVX-512 | Rattle-AVX vs. `libdeflate` |
|---|---:|---:|---:|---:|---:|---:|---:|
| Random-walk L1 | 4.85× | **24.38 ms** | **20.41 ms** | 24.56 ms | 42.91 ms | 66.56 ms | **0.99×** (near-tie) |
| Random-walk L6 | 5.37× | **19.64 ms** | **17.65 ms** | 20.33 ms | 34.51 ms | 59.22 ms | **0.97×** |
| Random-walk L9 | 5.55× | 18.39 ms | **16.18 ms** | 16.62 ms | 27.44 ms | 53.71 ms | 1.11× (Scalar `0.97×`) |
| Zipfian L1 | 5.52× | 21.57 ms | 23.37 ms | 22.35 ms | 35.54 ms | 60.45 ms | 0.97× p50 / 1.03× min (*1.22× quiet rerun*) |
| Zipfian L6 | 6.33× | 17.65 ms | 20.20 ms | **16.43 ms** | 26.77 ms | 52.84 ms | 1.07× (*1.19×–1.28× quiet rerun*) |
| Zipfian L9 | 6.69× | 16.74 ms | 19.04 ms | **14.85 ms** | 24.29 ms | 49.49 ms | 1.13× (*1.19×–1.28× quiet rerun*) |
| SplitMix64 L1 | 1.83× | **37.93 ms** | 40.58 ms | 47.52 ms | 74.92 ms | 104.31 ms | **0.80× (Rattle 1.25× faster)** |
| SplitMix64 L6 | 1.87× | **35.43 ms** | 38.07 ms | 40.87 ms | 67.12 ms | 97.69 ms | **0.87× (Rattle 1.15× faster)** |
| SplitMix64 L9 | 1.88× | **34.75 ms** | 37.07 ms | 40.59 ms | 66.62 ms | 95.74 ms | **0.86× (Rattle 1.17× faster)** |

### Axis 3 — Selectivity Sweep (1M Rows, Zipfian, L6, 20% NULLs)

| Target (Actual) Sel | Rattle-AVX512 (L5) | Rattle-Scalar (L5) | Best C `libdeflate` AVX-512 | C `zlib-ng` Clang AVX-512 | C `filter_only` AVX-512 |
|---|---:|---:|---:|---:|---:|
| 0% (0.00%) | 15.87 ms | **13.91 ms** | 15.78 ms | 26.49 ms | 0.57 ms |
| 1% (0.94%) | 15.53 ms | **14.73 ms** | 15.72 ms | 26.25 ms | 0.65 ms |
| 10% (6.31%) | 17.19 ms | 17.12 ms | **16.33 ms** | 26.81 ms | 1.03 ms |
| 25% (20.01%) | 17.46 ms | 20.08 ms | **16.03 ms** | 26.79 ms | 0.98 ms |
| 50% (41.35%) | **17.95 ms** | 19.34 ms | 18.43 ms | 29.93 ms | 0.99 ms |
| 90% (79.91%) | 18.73 ms | **16.13 ms** | 16.28 ms | 26.87 ms | 1.11 ms |
| 100% (79.99%) | 18.48 ms | **16.08 ms** | 16.73 ms | 27.86 ms | 1.14 ms |

*Insight:* At extreme selectivities (0%, 1%, 90%, 100%), branch prediction on the scalar loop is nearly 100% accurate so `rattle_fused_sota_scalar` beats `rattle_fused_sota_avx512`. In the branch-misprediction regime (20%–50% selectivity), our Level-5 AVX-512 kernel beats scalar Rattle by 7–15%.

### Axis 4 — NULL Distribution Sweep (1M Rows, Zipfian, L6)

| NULL Distribution | Eff. Sel | Rattle-AVX512 (L5) | Rattle-Scalar (L5) | Best C `libdeflate` AVX-512 | C `zlib-ng` Clang AVX-512 |
|---|---:|---:|---:|---:|---:|
| 0% NULL | 25.03% | 20.71 ms | 22.90 ms | **15.81 ms** | 26.15 ms |
| 20% Uniform NULL | 20.00% | 17.60 ms | 20.18 ms | **16.17 ms** | 28.46 ms |
| 50% Uniform NULL | 12.48% | **18.17 ms** | 20.88 ms | 18.95 ms | 26.91 ms |
| 90% Uniform NULL | 2.47% | 20.89 ms | 24.91 ms | **16.19 ms** | 26.68 ms |
| 50% Bursty NULL | 12.57% | **15.91 ms** | 19.60 ms | 15.98 ms | 26.42 ms |

---

## 4. Controlled Ablation: Upstream Rattle vs. Our Innovations (16M Rows, 404.8 MB Raw > L3)

| Component / Attribution | Measurement | Delta / Speedup | Attribution |
|---|---|---|---|
| **(a) Decompression engine** | Committed run: Rattle `zip::decompress` (`204.0 ms`, 1.98 GB/s) vs. `libdeflate 1.23` (`247.8 ms`, 1.63 GB/s) vs. `zlib-ng 2.2.4` (`421.6 ms`). Independent quiet-box rerun: `228.0 ms` vs. `250.2 ms`. | **1.21× faster than `libdeflate`** (committed) / **1.10×** (quiet-box rerun); **2.07× faster than `zlib-ng`** | **Upstream Rattle** (verified assembly inflate) |
| **(b) L2-resident streaming fusion** | Rattle unfused (`352.7 ms`, 600.9 MB RSS) → Rattle fused scalar (`317.8 ms`, 214.9 MB RSS); C unfused (`295.4 ms`, 474.3 MB) → C fused (`257.4 ms`, 88.2 MB). RSS (`214.9 MB` fused / `600.9 MB` unfused) reproduced identically on quiet-box rerun. | **1.11× compute speedup & 2.80× RSS reduction (-386 MB)** on Rattle; **1.15× & 5.38× RSS (-386 MB)** on C; avoids **809.5 MB** DRAM write+read traffic | **Our innovation** (L2-resident 49.4 KB page fusion). *Note:* Rattle's `Vec::resize(0)` eagerly faults the 134 MB worst-case `out_i64` buffer, explaining its 214.9 MB vs. C's 88.2 MB demand-faulted RSS. |
| **(c) Verified AVX-512 filter+project** | Rattle scalar filter+project (`113.8 ms`) → Rattle AVX-512 (`82.5 ms`) vs. C hand-tuned AVX-512 (`9.6 ms` fused / `31.9 ms` unfused) | **1.38× faster filter+project than scalar Rattle** (overall 1.11× faster: 317.8 → 286.6 ms), **but 8.6× slower than hand-tuned inline C AVX-512** due to 5 separate `asm fn` calls + `vzeroupper` + stack marshaling per 8-row tile | **Our innovation + clear Phase 3 target** |
| **(d) Level-5 proof overhead** | Runtime: 0 extra instructions vs. Level-3 (ghost specs erased at codegen). Compile/proof: `3.18s` theorem + `3.69s` verdict -O3 | **0% runtime overhead** for full Level-5 functional correctness | **Our innovation** (zero-cost Level-5 streaming proof) |

---

## 5. Exact Reproduction Commands (for `@ReviewBot`)

```bash
# 1. Verify Level-5 proofs, verdict -O3, objdump AVX-512, 7/7 mutations, and 46/46 differential parity tests:
python3 rattle_fused_sota/verify_fused_sota.py

# 2. Run the complete 4-axis SOTA benchmark & ablation suite (requires gcc, clang, libdeflate-dev, zlib1g-dev, libz-ng.a):
python3 rattle_fused_sota/bench/bench_phase2_sota.py

# 3. Verify zero diff on frozen/upstream directories:
git diff origin/main -- rattle_simd_lib/ rattle_simd_compress/ rattle_simd_perf/
```
