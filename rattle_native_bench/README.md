# Track 1 — Beat Optimized Native Languages

Additive, expert-quality multi-language benchmark suite for Rattle vs C / C++20 / Rust / NumPy / PyArrow / DuckDB / Polars.

**Zero diff** on `rattle_simd_lib/`, `rattle_simd_compress/`, `rattle_simd_perf/`, and every other existing tree. All sources live in `rattle_native_bench/`.

## What is measured

Six kernel families, each with a locked bit-for-bit oracle (`workloads/oracle.py`, wrapping two's-complement i64):

| id | kernel | output |
|---|---|---|
| `W1_numerical` | Horner cubic `y = ((a·3+5)·a+7)·a+b` | `n` i64 |
| `W2_filter` | `valid ∧ a > lo ∧ a < hi`, order-preserving compact (`vpcompressq` / branchless) | compacted `a` |
| `W3_cond_arith` | `CASE WHEN valid ∧ a > thresh THEN 3a+b ELSE 0` (branchless select) | `n` i64 |
| `W4_reduction` | wrapping sum / min / max / count over `valid ∧ a > thresh` | 4 i64 |
| `W5_bitmanip` | popcount of Arrow LSB-first validity + 10-bit unpack + compact | popcount + `u32[]` |
| `W6_compressed` | zlib-wrapped L2 tiles → fused filter-project (`3a+b`) | compacted i64 |

Datasets cover **structured** (`sorted`, `random_walk`, `low_entropy`) and **unpredictable** (`splitmix64`, `zipfian`, `bursty_nulls`) families. Layout matches Arrow LSB-first validity and the repo's 10-bit pack (`5` bytes / `4` values).

## Baselines (no strawmen)

- **C** — GCC and Clang, `-O3 -march=native -flto`:
  - `*_autovec`: scalar loops the compiler is allowed to vectorize
  - `*_avx2`: hand-written AVX2 (`-march=x86-64-v3 -mavx2`), runs on non-AVX-512 hosts
  - `*_avx512`: hand-written AVX-512F/VL/DQ/BW (`vpcompressq`, `vpmullq`, masked min/max), 64-byte aligned buffers, runtime ISA check
  - W6 inflaters: `libdeflate` (dlopen `libdeflate.so.0`), `zlib-ng` (dlopen), stock `zlib`
- **C++20** — GCC and Clang, `-std=c++20 -O3 -march=native -flto`, `std::span`, SIMD-friendly loops
- **Rust** — `RUSTFLAGS='-C target-cpu=native'`, release `opt-level=3, lto="fat", codegen-units=1`; `--isa scalar|avx2|avx512`; `flate2`+zlib and dlopen libdeflate/zlib-ng. Explicit `_mm512_*` kernels use `--features nightly-avx512` (the harness tries `RUSTC_BOOTSTRAP=1` first, then stable AVX2)
- **Engines** — NumPy, PyArrow compute, DuckDB (single-threaded, Arrow register, `ORDER BY idx`), Polars. Inputs (arrays / frames / `duckdb.connect()`) are built once; the timer is kernel/query only. W5 PyArrow/DuckDB/Polars rows are `SKIPPED` (`no_native_10bit_unpack`) — they never silently alias NumPy. Missing engines are skipped with logged versions. Threads pinned: `OMP_NUM_THREADS=1`, `OPENBLAS_NUM_THREADS=1`, `POLARS_MAX_THREADS=1`, `ARROW_NUM_THREADS=1`, DuckDB `PRAGMA threads=1`
- **Rattle** — scalar + SIMD `.rt` workers, persistent stdin protocol (load once, GO/ACK kernel loop, dump after the timer). Proofs are **Level-3 memory-safety & termination**, **not** functional equivalence to the oracle. `verify_rattle.py` writes `work/proof_manifest.json` (`proved`, `theorem_path`, `binary_sha256`) and exits non-zero if **either** crate fails. The harness refuses unverified binaries and always emits `SKIPPED` rattle rows (never drops them). SIMD scope: W1 SIMD, W2–W3 partial SIMD, W4–W6 scalar. Zero axioms/admits/unsafe/`--unproved`

## Smoke run (this VM)

From the repository root:

```bash
# unit tests (parity, randomized order, CI, report)
python3 -m pytest rattle_native_bench/tests -q

# compile available compilers + cargo, then a small randomized harness
python3 rattle_native_bench/harness/run.py --smoke
```

`--smoke` uses `n=512`, `page_rows=256`, 1 warmup + 3 trials, all six dataset kinds × all six workloads × every binary that compiled.

Outputs:

- `rattle_native_bench/results/track1_results_smoke.json`
- `rattle_native_bench/results/track1_results_smoke.md`

Confirm the frozen crates were not touched:

```bash
git diff origin/main -- rattle_simd_lib/ rattle_simd_compress/ rattle_simd_perf/
```

## Full live-box run

On the AVX-512 evaluation box with the Rattle toolchain:

```bash
export RATTLE_ROOT=/path/to/rattle          # contains build/rattle
python3 rattle_native_bench/baselines/rattle/verify_rattle.py

make -C rattle_native_bench/baselines/c -j
make -C rattle_native_bench/baselines/cpp -j
( cd rattle_native_bench/baselines/rust && RUSTFLAGS='-C target-cpu=native' \
    RUSTC_BOOTSTRAP=1 cargo build --release --features nightly-avx512 \
    || RUSTFLAGS='-C target-cpu=native' cargo build --release )

python3 rattle_native_bench/harness/run.py --full
# writes rattle_native_bench/results/track1_results.json
python3 rattle_native_bench/harness/render_report.py rattle_native_bench/results/track1_results.json
```

`--full` uses `n=1_048_576`, `page_rows=2048`, 5 warmup + 15 trials, 2000 bootstrap resamples, and `perf stat` when `perf_event_paranoid` allows it.

Optional knobs: `--seed`, `--warmup`, `--trials`, `--n`, `--page-rows`, `--workloads W1_numerical,W2_filter`, `--kinds splitmix64,zipfian`, `--skip-build`.

## Harness methodology

1. **Randomized cell order** of `(workload × dataset × implementation × decompressor)` with a seeded RNG (permutation check in the JSON)
2. **`timing_scope=kernel_only` on every row**: C/C++/Rust pre-allocate output + W5/W6 scratch outside the loop and pack result bytes after the timer; engines construct inputs once; Rattle is a persistent worker (no spawn / no full data pipe per trial)
3. **W6 decompressors are explicit** — never opaque `auto`. Native rows run `libdeflate`, `zlib-ng`, and stock `zlib` as separate cells so C/C++/Rust/Python can be compared on `zlib` and fast paths are compared only within the same decompressor. Rattle records `rattle_zip`. Engines record `zlib`
4. **Statistics**: p50, p95, mean, sample std, 95% bootstrap CI on the median; GB/s and Mrows/s from p50
5. **RSS**: `/proc/self/status` `VmHWM` per implementation process (`ru_maxrss` as a second channel)
6. **`perf stat`**: cycles, instructions, IPC, branches, branch-misses, cache-misses, LLC loads/misses — skipped with a logged reason if restricted
7. **Parity**: canonical `u64 count | u64 extra | payload` SHA-256 vs the locked Python oracle. Any mismatch is `PARITY_FAIL` and listed loudly
8. **Rattle proof gating**: `proved` + `binary_sha256` on every rattle row; absent/unverified binaries are explicit `SKIPPED`
9. **Structured outputs**: JSON + Markdown, including `timing_scope`, `decompressor`, and Level-3 proof labels

## Layout

```
rattle_native_bench/
  datasets/          SplitMix64 generators + on-disk .rtnb format
  workloads/         locked oracle
  baselines/c        GCC/Clang scalar · AVX2 · AVX-512
  baselines/cpp      C++20
  baselines/rust     Cargo workspace
  baselines/engines  NumPy / PyArrow / DuckDB / Polars
  baselines/rattle   scalar + SIMD .rt + verify_rattle.py
  harness/           run.py, stats, parity, perf, report
  tests/             pytest
  results/           JSON + Markdown (generated)
```
