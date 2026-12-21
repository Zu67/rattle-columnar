# Milestone G2-B: Pillar 5 Benchmark Report — Verified AVX-512 `vpcompressq` / `vpcompressd` Batch Filter

Apples-to-apples Pillar 5 benchmark comparing formally verified Level-5 Rattle batch `Filter` (`a[i] > thresh`, built on frozen G1 `rattle_simd_lib@48173096` + G2-A `rattle_simd_compress@4eaadc7f`) against hand-tuned `gcc -O3 -march=native` C AVX-512 `vpcompressq`/`vpcompressd`, C scalar (`-fno-tree-vectorize`), PyArrow, and DuckDB (single-threaded).

Raw JSON (including all 11 per-iteration paired samples): [`results/g2b_results.json`](results/g2b_results.json).

---

## 1. Environment, Verification & Trust Audit

| Property | Value |
|---|---|
| **CPU / ISA** | Intel(R) Xeon(R) Processor, `x86-64-v4+vbmi2+vnni+vpopcntdq` |
| **OS / Compiler** | Linux 6.12.115+ x86_64, `gcc (Debian 14.2.0-19) 14.2.0` |
| **Baselines** | C AVX-512 (`-O3 -march=native`), C scalar (`-O3 -march=native -fno-tree-vectorize`), PyArrow `26.0.1`, DuckDB `2.0.1` (`SET threads=1`, `con.sql(...).to_arrow_table()`) |
| **Workload** | `N = 1,000,000` non-periodic PCG64 signed integers in `[-500_000, 500_000)`, selectivities `~1%`, `~10%`, `~50%`, `~90%` (`thresh ∈ {490000, 400000, 0, -400000}`) |
| **Timing Protocol** | Pre-loaded in-memory buffers; **3 warmup + 11 alternated paired samples** (Rattle cached `op 11/12` vs C AVX-512 interleaved under one `time.perf_counter()` clock) |
| **Correctness** | Outside-timing **exact match count + full ordered SHA-256** verified across all engines on all 8 `(dtype, selectivity)` configs, plus post-timing cached-buffer SHA-256 dump (`op 21/22`) and `cached_mode` cross-op guard checks |

### Formal Verification & Disassembly Audit (`compress_worker`)

- **Zero escape hatches:** `0` forbidden tokens (`axiom`, `admit`, `sorry`, `postulate`, `unsafe`, `trusted`) across all 4 worker `.rt`/`.antt` files; **`0` `RattleAssembly` imports** (full Level-5 functional equality proved purely from `rattle_simd_lib.specs` + `rattle_simd_compress.specs`).
- **Verification timings (`rattle_driver`, 8 threads):**
  - `rattle_simd_lib` (G1 dep, untouched): `3.63 s`
  - `rattle_simd_compress` (G2-A dep): `3.28 s`
  - `compress_worker` (G2-B binary, full `rattle verdict -O3`): **`2.63 s`** (`theorem`: `1.74 s`, `verdict -O3`: `0.87 s`)
- **`objdump -d` audit on `compress_worker`:**
  - `vpcompressq`: **1**, `vpcompressd`: **1**, `vpcmpltq`: **1**, `vpcmpltd`: **1**
  - Unsigned vector compares (`vpcmpltu*`/`vpcmpgtu*`): **0**
  - `core::panicking::abort`: **0**
- **Zero-copy compaction loop:** Uses `core::slice::chunk_at_mut::<T, 8>(out, written)` with an `#[inline(always)]` wrapper so `v_compress_i64` / `v_compress_i32` writes directly into `out[written..written+8]` (overlapping unused zeroed tails on the next tile). The compiled non-zero compaction branch in `objdump -d` is **9 instructions** with zero stack tile copy and zero bounds checks.

---

## 2. `i64` Batch Filter Results (`N = 1,000,000`, `a[i] > thresh`)

All medians in **ms** (IQR in parentheses), throughput in **Mrows/s**, 11 timed samples after 3 warmups. Every row passed bit-for-bit ordered SHA-256 verification across all 5 engines.

| Selectivity (Matched) | SHA-256 (prefix) | Verified Rattle `vpcompressq` | C AVX-512 `vpcompressq` | Rattle / C AVX-512 | C scalar (`-fno-tree-vec`) | PyArrow 26.0.1 | DuckDB 2.0.1 (1t) | Speedup vs C scalar / PyArrow / DuckDB |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **1%** (10,089 / 1.01%) | `580e14113ecc` | **0.511 ms** (0.032) / **1,958 M/s** | 0.385 ms (0.029) / 2,600 M/s | **1.33×** | 0.779 ms | 0.760 ms | 1.855 ms | **1.53× / 1.49× / 3.63×** |
| **10%** (100,006 / 10.00%) | `9c222174890b` | **1.612 ms** (0.025) / **620 M/s** | 0.883 ms (0.026) / 1,133 M/s | **1.83×** | 1.940 ms | 1.292 ms | 1.868 ms | **1.20× / 0.80× / 1.16×** |
| **50%** (500,362 / 50.04%) | `733753177511` | **0.846 ms** (0.055) / **1,183 M/s** | 0.417 ms (0.032) / 2,396 M/s | **2.03×** | 4.412 ms | 3.134 ms | 2.265 ms | **5.22× / 3.71× / 2.68×** |
| **90%** (899,886 / 89.99%) | `f3075d046d22` | **0.869 ms** (0.058) / **1,151 M/s** | 0.548 ms (0.015) / 1,823 M/s | **1.58×** | 1.745 ms | 2.046 ms | 2.461 ms | **2.01× / 2.35× / 2.83×** |

---

## 3. `i32` Batch Filter Results (`N = 1,000,000`, `a[i] > thresh`)

Compares our verified **8-lane** `v_compress_i32` (`ymm` `vpcompressd`) against both **8-lane** C AVX-512 `vpcompressd` (apples-to-apples width) and **16-lane** C AVX-512 `vpcompressd` (`zmm` reference, 2× wider than `K = 8`). Every row passed bit-for-bit ordered SHA-256 verification across all 6 engines.

| Selectivity (Matched) | SHA-256 (prefix) | Verified Rattle 8-lane `vpcompressd` | C AVX-512 8-lane (`ymm`) | Rattle / C8 | C AVX-512 16-lane (`zmm` ref) | C scalar (`-fno-tree-vec`) | PyArrow 26.0.1 | DuckDB 2.0.1 (1t) | Speedup vs C scalar / PyArrow / DuckDB |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **1%** (9,953 / 1.00%) | `1f35a5ac6108` | **0.338 ms** (0.019) / **2,957 M/s** | 0.241 ms (0.008) / 4,152 M/s | **1.40×** | 0.198 ms (0.009) | 0.780 ms | 1.154 ms | 1.759 ms | **2.31× / 3.41× / 5.20×** |
| **10%** (99,757 / 9.98%) | `b94898e78768` | **0.988 ms** (0.024) / **1,012 M/s** | 0.710 ms (0.013) / 1,408 M/s | **1.39×** | 0.226 ms (0.002) | 1.943 ms | 1.707 ms | 1.723 ms | **1.97× / 1.73× / 1.74×** |
| **50%** (499,339 / 49.93%) | `94c3a3bfbeec` | **0.383 ms** (0.018) / **2,613 M/s** | 0.213 ms (0.005) / 4,690 M/s | **1.79×** | 0.201 ms (0.000) | 4.300 ms | 3.648 ms | 1.856 ms | **11.24× / 9.54× / 4.85×** |
| **90%** (899,964 / 90.00%) | `750b9480520a` | **0.396 ms** (0.028) / **2,527 M/s** | 0.266 ms (0.004) / 3,762 M/s | **1.49×** | 0.271 ms (0.015) | 1.667 ms | 2.302 ms | 2.033 ms | **4.21× / 5.82× / 5.14×** |

---

## 4. Honest Analysis: Closing the Pass 2B Compaction Gap

1. **Before vs. After (Pass 2B → G2-B):**
   - In Pass 2B (`PHASE3_REPORT.md`), Rattle AVX-512 used scalar bit-extraction compaction and trailed hand-tuned C AVX-512 `vpcompressq` by **1.29×–4.90×** (peaking at **4.25×** at 1M 50% sel / **4.90×** at 4M 50% sel, managing only **227 Mrows/s** at 50% sel).
   - With verified `rattle_simd_compress::v_compress_i64` + zero-copy `chunk_at_mut`, Rattle `i64` compaction now hits **1,151–1,958 Mrows/s** at 1%/50%/90% sel (**5.2× higher throughput** than Pass 2B at 50% sel), cutting the worst-case gap against hand-tuned C AVX-512 `vpcompressq` from **4.25×–4.90× down to 1.33×–2.03×** (`i64`) and **1.39×–1.79×** (`i32` 8-lane), while beating C scalar by up to **5.22×** (`i64`) / **11.24×** (`i32`), PyArrow by up to **3.71×** (`i64`) / **9.54×** (`i32`), and DuckDB (1t) by up to **3.63×** (`i64`) / **5.20×** (`i32`).
2. **Where the remaining 1.33×–2.03× gap vs. hand-tuned C comes from:**
   - Because Rattle `asm fn` primitives (`v_cmp_lt_i64` and `v_compress_i64`) are pre-proved standalone functions ending in `vzeroupper; ret`, each 8-row tile pays **2 cross-crate `call`/`vzeroupper`/`ret` boundaries** (250,000 calls per 1M rows ≈ 0.3–0.4 ms), whereas GCC inlines both intrinsics into a single tight loop with zero `vzeroupper` inside the loop.
   - At **10% selectivity**, `P(mask != 0) = 1 - 0.9^8 = 57%`, creating maximum branch-predictor entropy on `if mask != 0` in **both** C (`0.883 ms` vs `0.417 ms` at 50%) and Rattle (`1.612 ms` vs `0.846 ms` at 50%; PyArrow uses branchless/bitmap logic and edges out Rattle at 10% `i64` by `1.292 ms` vs `1.612 ms`). For `i32` 16-lane (`C16`), `1 - 0.9^16 = 81%` is predictable, so `C16` stays at `0.226 ms`.
   - Eliminating the remaining ~0.3 ms cross-crate `vzeroupper`/`call` overhead in a future milestone would come from a fused multi-tile (e.g. 256-row) verified filter+compress primitive inside `rattle_simd_compress`, keeping the `K = 8` contract intact.

---

## 5. One-Line Repro Command

```bash
/workspace/rattle-eval/.venv/bin/python3 rattle_simd_compress/bench/bench_compress.py --warmup 3 --iters 11
```
