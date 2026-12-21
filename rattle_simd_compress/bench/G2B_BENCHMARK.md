# Milestone G2-B: Pillar 5 Benchmark — Formally Verified Branchless AVX-512 `vpcompressq` / `vpcompressd` Batch Filter

> **Revision Note (`F-047`, `F-048`, `F-050`):** This report supersedes the initial branchy-C comparison. It adds **branchless** C AVX-512 (8-lane `i64`, 8-lane & 16-lane `i32`) and **branchless** C scalar baselines alongside the branchy variants, removes the `if mask != 0` branch from Rattle's `compress_worker` itself, uses rotated all-engine sampling (`--warmup 3 --iters 15`), records binary SHA-256 provenance, and states every headline ratio strictly against the **strongest** C baseline on each row.

---

## 1. Executive Summary (Strictly Against Strongest Baselines)

Workload: `SELECT a FROM t WHERE a > thresh` (order-preserving dense compaction) on `N = 1,000,000` deterministic non-periodic PCG64 signed integers in `[-500000, 500000)`, across 4 selectivities (`1%`, `10%`, `50%`, `90%`) for both `i64` and `i32`.

| Metric | `i64` (8-lane ZMM `vpcompressq`) | `i32` (8-lane YMM `vpcompressd`) |
|---|---|---|
| **Verified Rattle (branchless) median** | **0.547–1.055 ms** (948–1,828 Mrows/s) | **0.500–0.633 ms** (1,580–2,001 Mrows/s) |
| **vs. Strongest same-width C AVX-512** (`min(BL, BR)`) | **1.54×–1.91× slower** (`0.335–0.552 ms`) | **1.92×–3.24× slower** (`0.182–0.283 ms`) |
| **vs. Strongest 16-lane C AVX-512** (`min(BL, BR)`) | N/A (8-lane is full ZMM) | **1.95×–4.06× slower** (`0.134–0.278 ms`) |
| **vs. Strongest C scalar** (`c_scalar_branchless`) | **~tie to 1.66× slower** (committed 1% median `0.745 ms` / `0.73×` had bimodal ~0.52 ms vs ~0.75 ms samples; independent reruns show ~`0.48–0.52 ms`, i.e. ~tie to ~`1.3×` slower at 1% and `1.05×–1.66×` slower at 10%–90%) | **1.03×–1.44× slower** (`0.439–0.527 ms`) |
| **vs. Branchy C scalar** (`c_scalar_branchy`) | **1.56×–5.70× faster** (`0.854–4.513 ms`) | **1.64×–6.85× faster** (`0.821–4.337 ms`) |
| **vs. PyArrow** (`pyarrow.compute.filter`) | **1.98×–4.31× faster** (`1.081–3.413 ms`) | **2.56×–6.48× faster** (`1.281–4.100 ms`) |
| **vs. DuckDB (1 thread)** | **3.16×–3.92× faster** (`2.053–3.336 ms`) | **3.23×–5.54× faster** (`1.796–3.003 ms`) |
| **Exact ordered SHA-256 across all engines** | **4/4 exact match** | **4/4 exact match** |

### Branchless Fix in Rattle `compress_worker` (Before vs. After at 10% Selectivity)

Removing `if mask != 0` in `batch_filter_gt_i64` and `batch_filter_gt_i32` (calling `v_compress_i64` / `v_compress_i32` unconditionally on every 8-row tile, which is always in-bounds because `out.len() >= n + 8` and `written <= t * 8 <= n`) eliminated Rattle's 10%-selectivity branch-misprediction spike and simplified both Level-5 proofs:

| Config (10% sel) | Rattle Branchy (`6851869`) | Rattle Branchless (this rev) | Rattle Self-Speedup |
|---|---:|---:|---:|
| `i64` 10% sel | 1.612 ms (620 Mrows/s) | **0.574 ms (1,741 Mrows/s)** | **2.81× faster** |
| `i32` 10% sel | 0.988 ms (1,012 Mrows/s) | **0.597 ms (1,674 Mrows/s)** | **1.65× faster** |

---

## 2. Full Results Tables (`N = 1,000,000`, Rotated All-Engine Order, `--warmup 3 --iters 15`)

All medians and IQRs are in **milliseconds** (lower is faster). Every ratio is `Rattle_median / Baseline_median` (`< 1.00×` means Rattle is faster; `> 1.00×` means Rattle is slower).

### 2.1 `i64` Batch Filter (`a[i] > thresh`, 8-lane ZMM `vpcompressq`)

| Sel | Matched | Rattle (BL) med ± IQR | C AVX-512 BL med ± IQR | C AVX-512 BR med ± IQR | C Scalar BL med ± IQR | C Scalar BR med ± IQR | PyArrow med ± IQR | DuckDB 1t med ± IQR | vs Best C512 | vs Best C Scal | vs PyArrow | vs DuckDB |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **1%** | 10,089 | **0.547** ± 0.022 | 0.355 ± 0.049 | 0.441 ± 0.047 | 0.745 ± 0.232 | 0.854 ± 0.187 | 1.081 ± 0.295 | 2.142 ± 0.708 | **1.54×** | **0.73×** | **0.51×** | **0.26×** |
| **10%** | 100,006 | **0.574** ± 0.034 | 0.335 ± 0.012 | 0.937 ± 0.028 | 0.548 ± 0.028 | 2.045 ± 0.077 | 1.411 ± 0.058 | 2.053 ± 0.125 | **1.72×** | **1.05×** | **0.41×** | **0.28×** |
| **50%** | 500,362 | **0.792** ± 0.100 | 0.423 ± 0.018 | 0.431 ± 0.021 | 0.593 ± 0.031 | 4.513 ± 0.171 | 3.413 ± 0.089 | 2.701 ± 0.117 | **1.87×** | **1.34×** | **0.23×** | **0.29×** |
| **90%** | 899,886 | **1.055** ± 0.151 | 0.557 ± 0.026 | 0.552 ± 0.013 | 0.635 ± 0.042 | 1.811 ± 0.086 | 2.268 ± 0.188 | 3.336 ± 0.144 | **1.91×** | **1.66×** | **0.47×** | **0.32×** |

### 2.2 `i32` Batch Filter (`a[i] > thresh`, 8-lane YMM `vpcompressd` vs. 8-lane & 16-lane C)

| Sel | Matched | Rattle 8L (BL) med ± IQR | C8 BL med ± IQR | C8 BR med ± IQR | C16 BL med ± IQR | C16 BR med ± IQR | C Scal BL med ± IQR | C Scal BR med ± IQR | PyArrow med ± IQR | DuckDB 1t med ± IQR | vs Best C8 | vs Best C16 | vs Best C Scal | vs PyArrow | vs DuckDB |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **1%** | 9,953 | **0.500** ± 0.164 | 0.182 ± 0.018 | 0.250 ± 0.011 | 0.134 ± 0.008 | 0.208 ± 0.023 | 0.443 ± 0.019 | 0.821 ± 0.029 | 1.281 ± 0.315 | 1.796 ± 0.072 | **2.75×** | **3.73×** | **1.13×** | **0.39×** | **0.28×** |
| **10%** | 99,757 | **0.597** ± 0.166 | 0.184 ± 0.020 | 0.766 ± 0.069 | 0.147 ± 0.009 | 0.243 ± 0.040 | 0.444 ± 0.032 | 2.030 ± 0.114 | 2.135 ± 0.445 | 1.924 ± 0.111 | **3.24×** | **4.06×** | **1.34×** | **0.28×** | **0.31×** |
| **50%** | 499,339 | **0.633** ± 0.166 | 0.205 ± 0.017 | 0.207 ± 0.008 | 0.203 ± 0.002 | 0.200 ± 0.017 | 0.439 ± 0.025 | 4.337 ± 0.058 | 4.100 ± 0.554 | 2.042 ± 0.159 | **3.08×** | **3.16×** | **1.44×** | **0.15×** | **0.31×** |
| **90%** | 899,964 | **0.542** ± 0.126 | 0.283 ± 0.031 | 0.290 ± 0.026 | 0.278 ± 0.007 | 0.279 ± 0.014 | 0.527 ± 0.298 | 1.743 ± 0.144 | 3.295 ± 0.825 | 3.003 ± 0.993 | **1.92×** | **1.95×** | **1.03×** | **0.17×** | **0.18×** |

---

## 3. Microarchitectural Analysis (Honest Gap Accounting)

1. **Why Rattle is 1.54×–1.91× slower than branchless C AVX-512 on `i64` and 1.92×–3.24× slower on 8-lane `i32`:**
   - Because `rattle_simd_lib::v_cmp_lt_*` and `rattle_simd_compress::v_compress_*` are standalone pre-proved cross-crate `asm fn` primitives ending in `vzeroupper; ret`, every 8-row tile pays **2 cross-crate `call` + `vzeroupper` + `ret` boundaries** (250,000 calls per 1M rows ≈ **0.35–0.45 ms** fixed call/transition floor).
   - By contrast, GCC inlines `vpcmpnle*`, `popcnt`, and `vpcompress*` into a 9-instruction branchless loop with zero `call` and zero `vzeroupper` inside the loop.
   - Rattle's cached op timing (`worker.call(11|12, ...)`) also includes one pipe IPC round-trip per 1M-row call (~0.02 ms), whereas C runs in-process via `ctypes`.
2. **Why branchless C scalar (`out[w] = ai; w += (ai > thresh);`) beats Rattle at 10%–90% `i64` and all `i32` selectivities:**
   - Verified via `objdump -d`, GCC compiles `c_scalar_branchless_*` (`-O3 -march=native -fno-tree-vectorize`) to a tight 8-instruction scalar loop using `cmp` + `setg` + `movzbl` + `add` with zero conditional branches on `ai > thresh` and zero SIMD.
   - On 1M rows, that branchless scalar loop takes `0.439–0.527 ms` (`i32`) and `0.548–0.745 ms` (`i64`, with the committed 1% `i64` run bimodal between ~`0.52 ms` and ~`0.75 ms` and independent reruns clustering at ~`0.48–0.52 ms`). Because Rattle's per-8-row `call`/`vzeroupper` floor alone is ~`0.35–0.45 ms`, Rattle's verified 8-lane SIMD loop loses to branchless C scalar by `1.03×–1.44×` on `i32` and is roughly a tie to ~`1.66×` slower across all `i64` selectivities.
3. **8-lane vs. 16-lane width on `i32`:**
   - `rattle_simd_compress::v_compress_i32` matches Project B's `K = 8` tile contract (256-bit YMM), whereas `c_avx512_branchless_i32_16` uses full 512-bit ZMM (16 lanes/iter), giving C16 an additional `1.02×–1.36×` advantage over C8 at low selectivities (`1.95×–4.06×` over Rattle 8L).
4. **Comparison caveats for PyArrow / DuckDB:**
   - PyArrow (`pc.filter(a, pc.greater(a, thresh))`) and DuckDB (`SELECT a FROM t WHERE a > thresh`) allocate output buffers per call and include query/expression dispatch overhead, whereas Rattle and C write into pre-allocated output buffers.
5. **Clear path to closing the remaining gap (future work, out of scope for G2-B):**
   - A fused multi-tile verified filter+compress primitive inside `rattle_simd_compress` (amortizing `vzeroupper`/`ret` over e.g. 256 rows instead of 8 rows) would eliminate the ~0.35–0.45 ms call-boundary floor while keeping the `K = 8` ABI intact.

---

## 4. Trust, Verification, Disassembly & Provenance

- **Environment:** `Intel(R) Xeon(R) Processor`, `gcc (Debian 14.2.0-19) 14.2.0`, `PyArrow 26.0.1`, `DuckDB 2.0.1`, target `x86-64-v4+vbmi2+vnni+vpopcntdq`.
- **Zero escape hatches:** `0` forbidden tokens (`axiom`/`admit`/`sorry`/`postulate`/`unsafe`/`trusted`) and `0` `RattleAssembly` imports across all 4 `.rt`/`.antt` files in `rattle_simd_compress/bench/worker/`.
- **Verification timings (`rattle verdict -O3`):**
  - `rattle_simd_lib`: `4.07 s` total (`theorem` `2.55 s`)
  - `rattle_simd_compress`: `3.77 s` total (`theorem` `2.51 s`)
  - `compress_worker`: **`2.90 s` total** (`theorem` `1.62 s`, `rattle verdict -O3` `1.25 s`)
- **`objdump -d` audit on `compress_worker`:**
  - `vpcompressq = 1`, `vpcompressd = 1`, `vpcmpltq = 1`, `vpcmpltd = 1`
  - `unsigned_vec_cmp = 0`, `core::panicking::abort = 0`
  - **Branchless hot loops confirmed:** `0` conditional branches between `v_cmp_lt_i64` → `v_compress_i64` (2 inlined call sites in `main`) and `v_cmp_lt_i32` → `v_compress_i32` (1 call site in `batch_filter_gt_i32`).
- **`objdump -d` audit on `c_scalar_branchless_i64` / `c_scalar_branchless_i32`:**
  - `scalar_only = true`, `branchless_setcc = true`, `cond_jumps = ["je", "jne"]` (entry guard + loop back-edge only; zero branch on `ai > thresh`).
- **Binary SHA-256 provenance (recorded in `results/g2b_results.json`):**
  - `worker_sha256`: `a376999233c69448fee71a1d99e2b50498d06d00ec28b0ef87d278bc44214d6b`
  - `c_baseline_sha256` (`-O3 -march=native`): `00c6005a7b9d03d9192591490f39e2c1dbc04c2f4ee632eb6a60d34488603521`
  - `c_baseline_novec_sha256` (`-O3 -march=native -fno-tree-vectorize`): `25eefa4f19cd33de7433ef0865cce0300c9121f4453c8b520f19223728c9b65e`
- **Ordered SHA-256 output verification:** **8/8 configs** (`1%`, `10%`, `50%`, `90%` × `i64`/`i32`) matched exact count and full ordered SHA-256 across EVERY engine (including post-timing cached-buffer dump ops `21`/`22` on `compress_worker`) plus `F-041` cross-mode `cached_mode` rejection checks.

---

## 5. One-Line Repro Commands

Run with an active Python environment (e.g., a virtualenv) that has `pyarrow` and `duckdb` installed. When `--work-dir` is omitted, the script creates a unique temporary `rattle-g2b-work-*` build directory and removes it on exit.

Default invocation (reproduces `results/g2b_results.json` with `--warmup 3 --iters 15`):
```bash
python3 rattle_simd_compress/bench/bench_compress.py
```

Non-clobbering audit invocation (writes results to `/tmp`):
```bash
python3 rattle_simd_compress/bench/bench_compress.py --out /tmp/g2b_audit_results.json
```
