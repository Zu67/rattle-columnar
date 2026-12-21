# Track 1 — Beat Optimized Native Languages

Oracle: `track1-oracle-v1`
Created: 2026-12-21T16:34:45.109357+00:00
Config: n=1048576 page_rows=2048 warmup=5 trials=15 seed=12648430 timing_scope=`kernel_only`

## Host

- platform: Linux-6.12.115+-x86_64-with-glibc2.41
- python: 3.13.5
- engines: numpy 2.5.5, pyarrow 27.0.0, duckdb 2.0.1, polars 2.2.0
- perf: perf binary not on PATH
- threads pinned: OMP_NUM_THREADS=1, OPENBLAS_NUM_THREADS=1, MKL_NUM_THREADS=1, NUMEXPR_NUM_THREADS=1, POLARS_MAX_THREADS=1, ARROW_NUM_THREADS=1, RAYON_NUM_THREADS=1, duckdb=PRAGMA threads=1

## Proof level (Rattle)

- **level-3-memory-safety-and-termination**: memory-safety and termination. **Not** functional equivalence to the oracle.
- Rattle proofs establish memory-safety and termination (Level 3). They do not prove functional equivalence to the Track-1 oracle.

Rattle SIMD crate — which workloads actually execute SIMD instructions:

| workload | simd_scope |
|---|---|
| `W1_numerical` | `simd` |
| `W2_filter` | `partial_simd` |
| `W3_cond_arith` | `partial_simd` |
| `W4_reduction` | `scalar` |
| `W5_bitmanip` | `scalar` |
| `W6_compressed` | `scalar` |

## Builds

| artifact | ok | notes |
|---|---|---|
| `c_make` | True | ok |
| `c_gcc_autovec` | True | /workspace/rattle-columnar-track1/rattle_native_bench/baselines/c/build/c_gcc_autovec |
| `c_gcc_avx2` | True | /workspace/rattle-columnar-track1/rattle_native_bench/baselines/c/build/c_gcc_avx2 |
| `c_gcc_avx512` | True | /workspace/rattle-columnar-track1/rattle_native_bench/baselines/c/build/c_gcc_avx512 |
| `c_clang_autovec` | True | /workspace/rattle-columnar-track1/rattle_native_bench/baselines/c/build/c_clang_autovec |
| `c_clang_avx2` | True | /workspace/rattle-columnar-track1/rattle_native_bench/baselines/c/build/c_clang_avx2 |
| `c_clang_avx512` | True | /workspace/rattle-columnar-track1/rattle_native_bench/baselines/c/build/c_clang_avx512 |
| `cpp_make` | True | ok (g++ missing; cpp_clang only) |
| `cpp_gcc` | False | g++ missing |
| `cpp_clang` | True | /workspace/rattle-columnar-track1/rattle_native_bench/baselines/cpp/build/cpp_clang |
| `rust` | True | ok (nightly-avx512) |

## Summary

- cells: **696**  PASS **618**  PARITY_FAIL **0**  SKIPPED **78**
- randomized order is a permutation: `True`
- every timed cell records `timing_scope=kernel_only` (setup / encode / process-spawn outside the timer)

## W5_bitmanip

| dataset | impl | status | timing_scope | decompressor | proved | p50 | p95 | mean | std | CI95 | GB/s | Mrows/s | VmHWM KiB |
|---|---|---|---|---|---|---:|---:|---:|---:|---|---:|---:|---:|
| low_entropy | `c_clang_avx512` | PASS | `kernel_only` | `none` |  | 970.45 µs | 3.611 ms | 1.456 ms | 1.049 ms | 949.32 µs–1.175 ms | 26.07 | 1080.50 | 69052 |
| low_entropy | `cpp_clang` | PASS | `kernel_only` | `none` |  | 1.293 ms | 1.406 ms | 1.300 ms | 54.23 µs | 1.264 ms–1.306 ms | 19.56 | 810.79 | 70748 |
| sorted | `rattle_simd` | PASS | `kernel_only` | `none` | True | 1.719 ms | 1.754 ms | 1.724 ms | 17.24 µs | 1.712 ms–1.733 ms | 14.72 | 610.13 | -1 |
| bursty_nulls | `c_gcc_autovec` | PASS | `kernel_only` | `none` |  | 1.438 ms | 2.071 ms | 1.515 ms | 466.11 µs | 1.394 ms–1.523 ms | 17.60 | 729.33 | 71076 |
| bursty_nulls | `c_clang_avx512` | PASS | `kernel_only` | `none` |  | 880.30 µs | 905.12 µs | 886.06 µs | 10.16 µs | 879.19 µs–888.78 µs | 28.74 | 1191.16 | 71064 |
| random_walk | `engine_numpy` | PASS | `kernel_only` | `none` |  | 6.567 ms | 8.653 ms | 5.953 ms | 2.137 ms | 4.325 ms–6.669 ms | 3.85 | 159.67 | 162580 |
| splitmix64 | `c_clang_autovec` | PASS | `kernel_only` | `none` |  | 786.83 µs | 925.79 µs | 756.71 µs | 119.37 µs | 698.52 µs–794.21 µs | 32.15 | 1332.65 | 72000 |
| sorted | `rust_avx512` | PASS | `kernel_only` | `none` |  | 3.088 ms | 3.644 ms | 3.227 ms | 253.89 µs | 3.066 ms–3.412 ms | 8.19 | 339.60 | 71964 |
| sorted | `engine_polars` | SKIPPED | `kernel_only` | `none` |  | — | — | — | — | — |  |  | — |
| zipfian | `engine_polars` | SKIPPED | `kernel_only` | `none` |  | — | — | — | — | — |  |  | — |
| zipfian | `rattle_simd` | PASS | `kernel_only` | `none` | True | 2.771 ms | 3.045 ms | 2.815 ms | 117.68 µs | 2.754 ms–2.795 ms | 9.13 | 378.44 | -1 |
| low_entropy | `engine_pyarrow` | SKIPPED | `kernel_only` | `none` |  | — | — | — | — | — |  |  | — |
| sorted | `engine_pyarrow` | SKIPPED | `kernel_only` | `none` |  | — | — | — | — | — |  |  | — |
| zipfian | `c_clang_avx512` | PASS | `kernel_only` | `none` |  | 1.255 ms | 1.381 ms | 1.276 ms | 55.07 µs | 1.240 ms–1.266 ms | 20.15 | 835.35 | 70400 |
| sorted | `c_clang_autovec` | PASS | `kernel_only` | `none` |  | 599.50 µs | 4.630 ms | 1.142 ms | 1.420 ms | 595.58 µs–615.64 µs | 42.20 | 1749.10 | 70952 |
| splitmix64 | `engine_numpy` | PASS | `kernel_only` | `none` |  | 9.781 ms | 15.762 ms | 10.418 ms | 3.146 ms | 7.614 ms–13.828 ms | 2.59 | 107.21 | 166636 |
| bursty_nulls | `engine_polars` | SKIPPED | `kernel_only` | `none` |  | — | — | — | — | — |  |  | — |
| random_walk | `engine_polars` | SKIPPED | `kernel_only` | `none` |  | — | — | — | — | — |  |  | — |
| bursty_nulls | `engine_numpy` | PASS | `kernel_only` | `none` |  | 4.952 ms | 9.571 ms | 6.014 ms | 2.155 ms | 4.433 ms–6.110 ms | 5.11 | 211.75 | 167336 |
| sorted | `rust_avx2` | PASS | `kernel_only` | `none` |  | 2.683 ms | 2.771 ms | 2.549 ms | 334.29 µs | 2.553 ms–2.725 ms | 9.43 | 390.75 | 72092 |
| splitmix64 | `engine_pyarrow` | SKIPPED | `kernel_only` | `none` |  | — | — | — | — | — |  |  | — |
| sorted | `c_clang_avx512` | PASS | `kernel_only` | `none` |  | 931.48 µs | 951.77 µs | 935.45 µs | 9.69 µs | 928.77 µs–942.84 µs | 27.16 | 1125.71 | 70940 |
| zipfian | `engine_pyarrow` | SKIPPED | `kernel_only` | `none` |  | — | — | — | — | — |  |  | — |
| zipfian | `rust_avx2` | PASS | `kernel_only` | `none` |  | 2.786 ms | 3.039 ms | 2.832 ms | 140.77 µs | 2.768 ms–2.830 ms | 9.08 | 376.36 | 71876 |
| low_entropy | `rust_avx2` | PASS | `kernel_only` | `none` |  | 1.745 ms | 2.056 ms | 1.802 ms | 142.51 µs | 1.719 ms–1.795 ms | 14.49 | 600.74 | 68660 |
| low_entropy | `rust_avx512` | PASS | `kernel_only` | `none` |  | 1.992 ms | 2.785 ms | 2.110 ms | 357.39 µs | 1.887 ms–2.427 ms | 12.70 | 526.33 | 68544 |
| random_walk | `c_gcc_avx2` | PASS | `kernel_only` | `none` |  | 1.280 ms | 2.236 ms | 1.474 ms | 380.25 µs | 1.243 ms–1.856 ms | 19.77 | 819.49 | 70488 |
| random_walk | `rust_avx2` | PASS | `kernel_only` | `none` |  | 1.680 ms | 1.695 ms | 1.678 ms | 15.58 µs | 1.676 ms–1.691 ms | 15.06 | 624.15 | 70848 |
| zipfian | `c_gcc_avx512` | PASS | `kernel_only` | `none` |  | 723.47 µs | 777.56 µs | 735.67 µs | 30.12 µs | 721.12 µs–734.66 µs | 34.97 | 1449.36 | 70516 |
| sorted | `c_gcc_avx512` | PASS | `kernel_only` | `none` |  | 993.08 µs | 2.440 ms | 1.220 ms | 657.82 µs | 811.12 µs–1.228 ms | 25.47 | 1055.89 | 70912 |
| bursty_nulls | `rattle_scalar` | PASS | `kernel_only` | `none` | True | 1.582 ms | 1.636 ms | 1.589 ms | 26.34 µs | 1.571 ms–1.599 ms | 15.99 | 662.92 | -1 |
| bursty_nulls | `engine_pyarrow` | SKIPPED | `kernel_only` | `none` |  | — | — | — | — | — |  |  | — |
| sorted | `cpp_clang` | PASS | `kernel_only` | `none` |  | 772.27 µs | 807.99 µs | 777.78 µs | 16.34 µs | 766.86 µs–786.35 µs | 32.76 | 1357.78 | 72728 |
| sorted | `rattle_scalar` | PASS | `kernel_only` | `none` | True | 1.808 ms | 2.587 ms | 1.948 ms | 330.70 µs | 1.783 ms–1.932 ms | 13.99 | 580.09 | -1 |
| bursty_nulls | `c_clang_autovec` | PASS | `kernel_only` | `none` |  | 655.06 µs | 682.55 µs | 646.45 µs | 29.31 µs | 615.85 µs–662.81 µs | 38.62 | 1600.73 | 71068 |
| splitmix64 | `c_clang_avx2` | PASS | `kernel_only` | `none` |  | 1.475 ms | 1.523 ms | 1.466 ms | 50.86 µs | 1.439 ms–1.503 ms | 17.15 | 710.75 | 71916 |
| low_entropy | `c_clang_avx2` | PASS | `kernel_only` | `none` |  | 847.07 µs | 868.58 µs | 846.76 µs | 14.51 µs | 833.20 µs–852.43 µs | 29.86 | 1237.89 | 68984 |
| random_walk | `c_clang_avx512` | PASS | `kernel_only` | `none` |  | 939.38 µs | 972.95 µs | 943.21 µs | 17.55 µs | 925.57 µs–956.95 µs | 26.93 | 1116.24 | 70404 |
| bursty_nulls | `cpp_clang` | PASS | `kernel_only` | `none` |  | 789.98 µs | 860.58 µs | 800.23 µs | 35.26 µs | 778.30 µs–825.45 µs | 32.02 | 1327.34 | 72748 |
| low_entropy | `rattle_scalar` | PASS | `kernel_only` | `none` | True | 2.947 ms | 3.138 ms | 2.962 ms | 98.78 µs | 2.893 ms–3.017 ms | 8.59 | 355.86 | -1 |
| zipfian | `c_clang_avx2` | PASS | `kernel_only` | `none` |  | 870.05 µs | 1.501 ms | 1.004 ms | 249.96 µs | 848.21 µs–1.203 ms | 29.08 | 1205.18 | 70536 |
| bursty_nulls | `rattle_simd` | PASS | `kernel_only` | `none` | True | 1.581 ms | 1.813 ms | 1.627 ms | 141.75 µs | 1.565 ms–1.633 ms | 16.01 | 663.43 | -1 |
| random_walk | `rust_avx512` | PASS | `kernel_only` | `none` |  | 2.715 ms | 2.907 ms | 2.460 ms | 484.03 µs | 1.915 ms–2.806 ms | 9.32 | 386.17 | 70884 |
| low_entropy | `rattle_simd` | PASS | `kernel_only` | `none` | True | 1.717 ms | 4.284 ms | 2.163 ms | 982.28 µs | 1.699 ms–1.723 ms | 14.73 | 610.59 | -1 |
| random_walk | `engine_duckdb` | SKIPPED | `kernel_only` | `none` |  | — | — | — | — | — |  |  | — |
| splitmix64 | `rust_avx2` | PASS | `kernel_only` | `none` |  | 3.762 ms | 3.931 ms | 3.776 ms | 88.12 µs | 3.723 ms–3.771 ms | 6.72 | 278.73 | 75712 |
| low_entropy | `c_gcc_avx2` | PASS | `kernel_only` | `none` |  | 1.386 ms | 1.563 ms | 1.388 ms | 112.44 µs | 1.270 ms–1.435 ms | 18.25 | 756.65 | 68976 |
| zipfian | `c_clang_autovec` | PASS | `kernel_only` | `none` |  | 596.48 µs | 614.35 µs | 595.24 µs | 10.35 µs | 587.01 µs–598.61 µs | 42.41 | 1757.94 | 70484 |
| bursty_nulls | `engine_duckdb` | SKIPPED | `kernel_only` | `none` |  | — | — | — | — | — |  |  | — |
| random_walk | `c_clang_avx2` | PASS | `kernel_only` | `none` |  | 1.365 ms | 1.668 ms | 1.432 ms | 243.13 µs | 1.361 ms–1.382 ms | 18.53 | 768.19 | 70332 |
| random_walk | `rust_scalar` | PASS | `kernel_only` | `none` |  | 1.796 ms | 1.972 ms | 1.808 ms | 106.93 µs | 1.729 ms–1.879 ms | 14.09 | 584.00 | 70888 |
| zipfian | `engine_numpy` | PASS | `kernel_only` | `none` |  | 7.622 ms | 15.496 ms | 10.072 ms | 3.904 ms | 6.565 ms–13.218 ms | 3.32 | 137.57 | 163340 |
| low_entropy | `c_clang_autovec` | PASS | `kernel_only` | `none` |  | 563.57 µs | 582.88 µs | 567.99 µs | 8.69 µs | 562.37 µs–575.66 µs | 44.89 | 1860.60 | 68968 |
| bursty_nulls | `c_gcc_avx2` | PASS | `kernel_only` | `none` |  | 1.261 ms | 1.401 ms | 1.278 ms | 62.59 µs | 1.239 ms–1.293 ms | 20.06 | 831.38 | 71076 |
| zipfian | `rattle_scalar` | PASS | `kernel_only` | `none` | True | 2.806 ms | 3.374 ms | 2.913 ms | 276.77 µs | 2.753 ms–2.892 ms | 9.02 | 373.75 | -1 |
| zipfian | `rust_scalar` | PASS | `kernel_only` | `none` |  | 3.445 ms | 4.215 ms | 3.421 ms | 683.60 µs | 2.733 ms–4.103 ms | 7.34 | 304.40 | 71840 |
| splitmix64 | `c_clang_avx512` | PASS | `kernel_only` | `none` |  | 1.092 ms | 1.147 ms | 1.090 ms | 40.24 µs | 1.072 ms–1.115 ms | 23.16 | 959.94 | 71964 |
| splitmix64 | `rattle_scalar` | PASS | `kernel_only` | `none` | True | 3.894 ms | 4.653 ms | 4.069 ms | 310.12 µs | 3.833 ms–4.208 ms | 6.50 | 269.29 | -1 |
| random_walk | `c_gcc_autovec` | PASS | `kernel_only` | `none` |  | 1.220 ms | 1.864 ms | 1.316 ms | 241.76 µs | 1.206 ms–1.233 ms | 20.73 | 859.34 | 70320 |
| random_walk | `rattle_simd` | PASS | `kernel_only` | `none` | True | 1.754 ms | 2.140 ms | 1.828 ms | 159.62 µs | 1.740 ms–1.853 ms | 14.42 | 597.89 | -1 |
| zipfian | `c_gcc_autovec` | PASS | `kernel_only` | `none` |  | 1.241 ms | 1.484 ms | 1.275 ms | 94.40 µs | 1.218 ms–1.274 ms | 20.38 | 844.80 | 70392 |
| zipfian | `cpp_clang` | PASS | `kernel_only` | `none` |  | 1.177 ms | 1.252 ms | 1.127 ms | 137.77 µs | 1.137 ms–1.216 ms | 21.50 | 891.05 | 72284 |
| splitmix64 | `engine_polars` | SKIPPED | `kernel_only` | `none` |  | — | — | — | — | — |  |  | — |
| low_entropy | `c_gcc_avx512` | PASS | `kernel_only` | `none` |  | 731.98 µs | 778.98 µs | 739.02 µs | 28.10 µs | 726.29 µs–736.67 µs | 34.56 | 1432.53 | 69004 |
| bursty_nulls | `c_clang_avx2` | PASS | `kernel_only` | `none` |  | 955.55 µs | 1.421 ms | 1.039 ms | 186.06 µs | 933.62 µs–1.024 ms | 26.47 | 1097.36 | 71136 |
| zipfian | `engine_duckdb` | SKIPPED | `kernel_only` | `none` |  | — | — | — | — | — |  |  | — |
| random_walk | `rattle_scalar` | PASS | `kernel_only` | `none` | True | 2.606 ms | 2.953 ms | 2.409 ms | 477.96 µs | 1.878 ms–2.851 ms | 9.71 | 402.38 | -1 |
| zipfian | `rust_avx512` | PASS | `kernel_only` | `none` |  | 2.733 ms | 3.066 ms | 2.785 ms | 166.54 µs | 2.679 ms–2.802 ms | 9.26 | 383.64 | 71856 |
| low_entropy | `engine_duckdb` | SKIPPED | `kernel_only` | `none` |  | — | — | — | — | — |  |  | — |
| sorted | `engine_numpy` | PASS | `kernel_only` | `none` |  | 5.962 ms | 14.711 ms | 8.347 ms | 4.096 ms | 4.938 ms–10.858 ms | 4.24 | 175.89 | 163756 |
| random_walk | `c_clang_autovec` | PASS | `kernel_only` | `none` |  | 632.06 µs | 866.57 µs | 675.20 µs | 96.66 µs | 613.94 µs–668.21 µs | 40.02 | 1658.98 | 70452 |
| splitmix64 | `rust_avx512` | PASS | `kernel_only` | `none` |  | 3.765 ms | 3.851 ms | 3.777 ms | 47.91 µs | 3.741 ms–3.782 ms | 6.72 | 278.50 | 75660 |
| low_entropy | `engine_polars` | SKIPPED | `kernel_only` | `none` |  | — | — | — | — | — |  |  | — |
| sorted | `c_clang_avx2` | PASS | `kernel_only` | `none` |  | 860.08 µs | 1.267 ms | 955.07 µs | 193.95 µs | 849.08 µs–1.079 ms | 29.41 | 1219.16 | 70884 |
| random_walk | `cpp_clang` | PASS | `kernel_only` | `none` |  | 814.77 µs | 1.202 ms | 916.37 µs | 171.57 µs | 789.50 µs–1.108 ms | 31.05 | 1286.95 | 72144 |
| bursty_nulls | `c_gcc_avx512` | PASS | `kernel_only` | `none` |  | 837.70 µs | 904.56 µs | 826.42 µs | 63.74 µs | 792.64 µs–868.82 µs | 30.20 | 1251.74 | 71140 |
| sorted | `rust_scalar` | PASS | `kernel_only` | `none` |  | 1.691 ms | 1.899 ms | 1.726 ms | 107.53 µs | 1.677 ms–1.716 ms | 14.96 | 620.11 | 71940 |
| sorted | `c_gcc_autovec` | PASS | `kernel_only` | `none` |  | 1.270 ms | 1.502 ms | 1.296 ms | 133.47 µs | 1.248 ms–1.280 ms | 19.91 | 825.38 | 70984 |
| low_entropy | `engine_numpy` | PASS | `kernel_only` | `none` |  | 11.321 ms | 21.754 ms | 10.734 ms | 6.049 ms | 5.777 ms–12.908 ms | 2.23 | 92.62 | 160424 |
| low_entropy | `rust_scalar` | PASS | `kernel_only` | `none` |  | 2.775 ms | 2.955 ms | 2.776 ms | 113.47 µs | 2.729 ms–2.797 ms | 9.12 | 377.92 | 68560 |
| bursty_nulls | `rust_scalar` | PASS | `kernel_only` | `none` |  | 1.727 ms | 2.038 ms | 1.804 ms | 144.06 µs | 1.699 ms–1.909 ms | 14.65 | 607.14 | 75436 |
| splitmix64 | `c_gcc_autovec` | PASS | `kernel_only` | `none` |  | 2.527 ms | 2.574 ms | 2.528 ms | 34.38 µs | 2.507 ms–2.552 ms | 10.01 | 414.87 | 71928 |
| bursty_nulls | `rust_avx2` | PASS | `kernel_only` | `none` |  | 2.361 ms | 2.752 ms | 2.336 ms | 370.34 µs | 2.269 ms–2.661 ms | 10.72 | 444.15 | 75560 |
| sorted | `engine_duckdb` | SKIPPED | `kernel_only` | `none` |  | — | — | — | — | — |  |  | — |
| zipfian | `c_gcc_avx2` | PASS | `kernel_only` | `none` |  | 2.259 ms | 3.381 ms | 2.298 ms | 910.70 µs | 1.262 ms–3.306 ms | 11.20 | 464.22 | 70568 |
| bursty_nulls | `rust_avx512` | PASS | `kernel_only` | `none` |  | 1.775 ms | 2.810 ms | 2.003 ms | 426.95 µs | 1.725 ms–2.095 ms | 14.25 | 590.69 | 75564 |
| random_walk | `c_gcc_avx512` | PASS | `kernel_only` | `none` |  | 751.23 µs | 992.24 µs | 791.06 µs | 101.34 µs | 725.73 µs–803.46 µs | 33.67 | 1395.82 | 70416 |
| random_walk | `engine_pyarrow` | SKIPPED | `kernel_only` | `none` |  | — | — | — | — | — |  |  | — |
| splitmix64 | `rattle_simd` | PASS | `kernel_only` | `none` | True | 3.836 ms | 3.905 ms | 3.841 ms | 39.95 µs | 3.812 ms–3.866 ms | 6.59 | 273.32 | -1 |
| sorted | `c_gcc_avx2` | PASS | `kernel_only` | `none` |  | 1.247 ms | 1.279 ms | 1.247 ms | 23.77 µs | 1.226 ms–1.259 ms | 20.29 | 841.03 | 70964 |
| splitmix64 | `rust_scalar` | PASS | `kernel_only` | `none` |  | 4.765 ms | 5.014 ms | 4.684 ms | 324.71 µs | 4.621 ms–4.851 ms | 5.31 | 220.05 | 75588 |
| splitmix64 | `engine_duckdb` | SKIPPED | `kernel_only` | `none` |  | — | — | — | — | — |  |  | — |
| splitmix64 | `c_gcc_avx2` | PASS | `kernel_only` | `none` |  | 2.213 ms | 2.274 ms | 2.175 ms | 118.79 µs | 2.182 ms–2.233 ms | 11.43 | 473.84 | 72012 |
| splitmix64 | `c_gcc_avx512` | PASS | `kernel_only` | `none` |  | 1.093 ms | 1.430 ms | 1.058 ms | 332.64 µs | 772.99 µs–1.119 ms | 23.15 | 959.49 | 71940 |
| low_entropy | `c_gcc_autovec` | PASS | `kernel_only` | `none` |  | 2.208 ms | 2.828 ms | 2.065 ms | 564.77 µs | 2.187 ms–2.249 ms | 11.46 | 474.95 | 68984 |
| splitmix64 | `cpp_clang` | PASS | `kernel_only` | `none` |  | 788.94 µs | 808.94 µs | 786.88 µs | 14.38 µs | 772.06 µs–793.32 µs | 32.06 | 1329.09 | 73620 |

## W6_compressed

W6 rows are grouped by **decompressor** (`libdeflate`, `zlib-ng`, `zlib`, `rattle_zip`). Compare C/C++/Rust/Python on stock `zlib`; compare fast paths only within the same decompressor.

### decompressor `libdeflate`

| dataset | impl | status | timing_scope | decompressor | proved | p50 | p95 | mean | std | CI95 | GB/s | Mrows/s | VmHWM KiB |
|---|---|---|---|---|---|---:|---:|---:|---:|---|---:|---:|---:|
| low_entropy | `c_gcc_avx2` | PASS | `kernel_only` | `libdeflate` |  | 28.136 ms | 29.464 ms | 28.329 ms | 571.68 µs | 27.965 ms–28.421 ms | 0.90 | 37.27 | 65828 |
| splitmix64 | `rust_avx2` | PASS | `kernel_only` | `libdeflate` |  | 38.950 ms | 50.898 ms | 42.504 ms | 5.645 ms | 38.785 ms–45.990 ms | 0.65 | 26.92 | 75664 |
| bursty_nulls | `c_clang_autovec` | PASS | `kernel_only` | `libdeflate` |  | 38.833 ms | 48.071 ms | 40.716 ms | 3.881 ms | 38.368 ms–40.762 ms | 0.65 | 27.00 | 67064 |
| splitmix64 | `c_gcc_avx2` | PASS | `kernel_only` | `libdeflate` |  | 48.179 ms | 48.769 ms | 47.009 ms | 2.728 ms | 46.595 ms–48.498 ms | 0.53 | 21.76 | 67848 |
| random_walk | `c_clang_autovec` | PASS | `kernel_only` | `libdeflate` |  | 30.146 ms | 32.225 ms | 30.467 ms | 752.57 µs | 30.049 ms–30.388 ms | 0.84 | 34.78 | 64432 |
| sorted | `rust_scalar` | PASS | `kernel_only` | `libdeflate` |  | 40.669 ms | 43.452 ms | 41.082 ms | 1.233 ms | 40.342 ms–41.096 ms | 0.62 | 25.78 | 72048 |
| zipfian | `c_gcc_avx2` | PASS | `kernel_only` | `libdeflate` |  | 32.578 ms | 33.470 ms | 32.783 ms | 455.17 µs | 32.458 ms–33.108 ms | 0.78 | 32.19 | 63908 |
| bursty_nulls | `rust_avx2` | PASS | `kernel_only` | `libdeflate` |  | 45.900 ms | 51.327 ms | 45.798 ms | 3.470 ms | 45.148 ms–46.710 ms | 0.55 | 22.84 | 75360 |
| splitmix64 | `c_clang_autovec` | PASS | `kernel_only` | `libdeflate` |  | 38.959 ms | 78.783 ms | 45.901 ms | 15.416 ms | 38.508 ms–45.212 ms | 0.65 | 26.91 | 67892 |
| bursty_nulls | `c_clang_avx512` | PASS | `kernel_only` | `libdeflate` |  | 38.497 ms | 45.267 ms | 39.582 ms | 3.009 ms | 37.666 ms–40.571 ms | 0.66 | 27.24 | 67016 |
| zipfian | `c_gcc_avx512` | PASS | `kernel_only` | `libdeflate` |  | 32.247 ms | 34.488 ms | 32.761 ms | 941.40 µs | 32.169 ms–33.057 ms | 0.78 | 32.52 | 63832 |
| low_entropy | `rust_scalar` | PASS | `kernel_only` | `libdeflate` |  | 31.527 ms | 35.549 ms | 31.502 ms | 3.156 ms | 28.341 ms–34.464 ms | 0.80 | 33.26 | 68448 |
| splitmix64 | `c_gcc_autovec` | PASS | `kernel_only` | `libdeflate` |  | 43.797 ms | 47.412 ms | 43.592 ms | 2.904 ms | 41.461 ms–46.065 ms | 0.58 | 23.94 | 67828 |
| splitmix64 | `cpp_clang` | PASS | `kernel_only` | `libdeflate` |  | 42.829 ms | 48.514 ms | 42.898 ms | 4.295 ms | 39.013 ms–46.764 ms | 0.59 | 24.48 | 69708 |
| sorted | `c_gcc_avx2` | PASS | `kernel_only` | `libdeflate` |  | 39.461 ms | 39.923 ms | 39.550 ms | 216.06 µs | 39.396 ms–39.722 ms | 0.64 | 26.57 | 66904 |
| random_walk | `c_clang_avx2` | PASS | `kernel_only` | `libdeflate` |  | 30.890 ms | 34.176 ms | 31.582 ms | 1.722 ms | 30.460 ms–32.796 ms | 0.82 | 33.95 | 64452 |
| random_walk | `rust_scalar` | PASS | `kernel_only` | `libdeflate` |  | 30.697 ms | 32.911 ms | 31.109 ms | 919.62 µs | 30.575 ms–30.828 ms | 0.82 | 34.16 | 70960 |
| zipfian | `rust_avx512` | PASS | `kernel_only` | `libdeflate` |  | 32.152 ms | 33.535 ms | 32.320 ms | 705.08 µs | 31.738 ms–32.761 ms | 0.79 | 32.61 | 71872 |
| sorted | `rust_avx512` | PASS | `kernel_only` | `libdeflate` |  | 39.830 ms | 40.500 ms | 39.814 ms | 491.00 µs | 39.357 ms–40.285 ms | 0.64 | 26.33 | 72096 |
| sorted | `cpp_clang` | PASS | `kernel_only` | `libdeflate` |  | 40.803 ms | 43.842 ms | 40.972 ms | 1.617 ms | 39.564 ms–41.908 ms | 0.62 | 25.70 | 68672 |
| bursty_nulls | `c_gcc_autovec` | PASS | `kernel_only` | `libdeflate` |  | 38.092 ms | 39.893 ms | 38.324 ms | 752.53 µs | 37.899 ms–38.504 ms | 0.66 | 27.53 | 67024 |
| random_walk | `c_gcc_autovec` | PASS | `kernel_only` | `libdeflate` |  | 31.118 ms | 33.227 ms | 31.523 ms | 998.33 µs | 30.938 ms–31.717 ms | 0.81 | 33.70 | 64448 |
| random_walk | `rust_avx2` | PASS | `kernel_only` | `libdeflate` |  | 37.144 ms | 40.690 ms | 36.069 ms | 3.511 ms | 34.236 ms–38.048 ms | 0.68 | 28.23 | 70928 |
| zipfian | `c_gcc_autovec` | PASS | `kernel_only` | `libdeflate` |  | 32.034 ms | 34.768 ms | 32.545 ms | 1.223 ms | 31.914 ms–32.692 ms | 0.79 | 32.73 | 63892 |
| zipfian | `c_clang_avx2` | PASS | `kernel_only` | `libdeflate` |  | 32.599 ms | 33.658 ms | 32.766 ms | 550.99 µs | 32.317 ms–33.234 ms | 0.78 | 32.17 | 63812 |
| splitmix64 | `c_gcc_avx512` | PASS | `kernel_only` | `libdeflate` |  | 42.219 ms | 47.392 ms | 41.932 ms | 4.026 ms | 38.418 ms–44.425 ms | 0.60 | 24.84 | 67956 |
| bursty_nulls | `cpp_clang` | PASS | `kernel_only` | `libdeflate` |  | 39.761 ms | 58.726 ms | 43.212 ms | 7.174 ms | 38.603 ms–43.371 ms | 0.64 | 26.37 | 68692 |
| splitmix64 | `rust_avx512` | PASS | `kernel_only` | `libdeflate` |  | 38.238 ms | 42.205 ms | 38.887 ms | 1.638 ms | 38.068 ms–38.881 ms | 0.66 | 27.42 | 75508 |
| low_entropy | `rust_avx512` | PASS | `kernel_only` | `libdeflate` |  | 37.536 ms | 55.241 ms | 38.066 ms | 8.886 ms | 31.764 ms–39.507 ms | 0.67 | 27.94 | 68476 |
| low_entropy | `cpp_clang` | PASS | `kernel_only` | `libdeflate` |  | 29.601 ms | 37.132 ms | 31.490 ms | 3.663 ms | 28.497 ms–34.608 ms | 0.85 | 35.42 | 67716 |
| sorted | `rust_avx2` | PASS | `kernel_only` | `libdeflate` |  | 40.703 ms | 45.999 ms | 41.466 ms | 2.300 ms | 39.887 ms–41.777 ms | 0.62 | 25.76 | 72004 |
| sorted | `c_clang_avx2` | PASS | `kernel_only` | `libdeflate` |  | 39.502 ms | 39.705 ms | 39.516 ms | 118.53 µs | 39.401 ms–39.622 ms | 0.64 | 26.55 | 66976 |
| sorted | `c_clang_autovec` | PASS | `kernel_only` | `libdeflate` |  | 40.165 ms | 41.201 ms | 40.201 ms | 807.01 µs | 39.834 ms–40.242 ms | 0.63 | 26.11 | 66936 |
| splitmix64 | `c_clang_avx2` | PASS | `kernel_only` | `libdeflate` |  | 39.370 ms | 43.341 ms | 39.916 ms | 1.665 ms | 38.785 ms–39.613 ms | 0.64 | 26.63 | 67952 |
| bursty_nulls | `c_gcc_avx512` | PASS | `kernel_only` | `libdeflate` |  | 44.766 ms | 49.174 ms | 45.371 ms | 3.327 ms | 44.167 ms–45.080 ms | 0.57 | 23.42 | 67124 |
| zipfian | `c_clang_avx512` | PASS | `kernel_only` | `libdeflate` |  | 40.390 ms | 72.684 ms | 44.696 ms | 14.356 ms | 35.099 ms–53.833 ms | 0.63 | 25.96 | 63896 |
| random_walk | `rust_avx512` | PASS | `kernel_only` | `libdeflate` |  | 36.606 ms | 39.586 ms | 35.741 ms | 3.333 ms | 32.806 ms–38.629 ms | 0.69 | 28.64 | 70928 |
| sorted | `c_clang_avx512` | PASS | `kernel_only` | `libdeflate` |  | 41.079 ms | 42.216 ms | 40.716 ms | 1.126 ms | 39.783 ms–41.395 ms | 0.62 | 25.53 | 66912 |
| low_entropy | `c_clang_autovec` | PASS | `kernel_only` | `libdeflate` |  | 34.476 ms | 35.002 ms | 34.415 ms | 433.92 µs | 33.934 ms–34.698 ms | 0.73 | 30.41 | 65864 |
| sorted | `c_gcc_autovec` | PASS | `kernel_only` | `libdeflate` |  | 44.500 ms | 71.537 ms | 48.805 ms | 12.398 ms | 40.682 ms–50.433 ms | 0.57 | 23.56 | 66880 |
| bursty_nulls | `rust_scalar` | PASS | `kernel_only` | `libdeflate` |  | 40.856 ms | 50.128 ms | 42.859 ms | 4.576 ms | 39.960 ms–43.477 ms | 0.62 | 25.67 | 75376 |
| bursty_nulls | `rust_avx512` | PASS | `kernel_only` | `libdeflate` |  | 37.486 ms | 40.357 ms | 38.125 ms | 1.145 ms | 37.354 ms–38.731 ms | 0.67 | 27.97 | 75548 |
| splitmix64 | `rust_scalar` | PASS | `kernel_only` | `libdeflate` |  | 40.012 ms | 57.001 ms | 43.317 ms | 11.735 ms | 39.154 ms–40.320 ms | 0.63 | 26.21 | 75420 |
| low_entropy | `rust_avx2` | PASS | `kernel_only` | `libdeflate` |  | 27.784 ms | 28.641 ms | 27.964 ms | 469.30 µs | 27.619 ms–28.022 ms | 0.91 | 37.74 | 68508 |
| random_walk | `c_gcc_avx512` | PASS | `kernel_only` | `libdeflate` |  | 35.240 ms | 38.421 ms | 35.363 ms | 2.110 ms | 33.403 ms–37.191 ms | 0.72 | 29.75 | 64520 |
| splitmix64 | `c_clang_avx512` | PASS | `kernel_only` | `libdeflate` |  | 43.532 ms | 45.866 ms | 43.912 ms | 1.400 ms | 42.775 ms–44.904 ms | 0.58 | 24.09 | 67868 |
| low_entropy | `c_gcc_autovec` | PASS | `kernel_only` | `libdeflate` |  | 34.509 ms | 35.192 ms | 34.162 ms | 938.81 µs | 33.820 ms–34.700 ms | 0.73 | 30.39 | 65936 |
| random_walk | `c_clang_avx512` | PASS | `kernel_only` | `libdeflate` |  | 30.736 ms | 32.094 ms | 30.746 ms | 885.88 µs | 30.074 ms–31.262 ms | 0.82 | 34.12 | 64556 |
| zipfian | `cpp_clang` | PASS | `kernel_only` | `libdeflate` |  | 39.653 ms | 40.708 ms | 39.610 ms | 827.55 µs | 39.195 ms–39.936 ms | 0.64 | 26.44 | 65692 |
| sorted | `c_gcc_avx512` | PASS | `kernel_only` | `libdeflate` |  | 41.281 ms | 42.755 ms | 41.008 ms | 1.407 ms | 39.636 ms–41.898 ms | 0.61 | 25.40 | 66980 |
| bursty_nulls | `c_gcc_avx2` | PASS | `kernel_only` | `libdeflate` |  | 38.473 ms | 48.344 ms | 40.450 ms | 3.844 ms | 38.395 ms–39.032 ms | 0.66 | 27.25 | 67004 |
| bursty_nulls | `c_clang_avx2` | PASS | `kernel_only` | `libdeflate` |  | 42.053 ms | 47.531 ms | 42.312 ms | 3.765 ms | 40.243 ms–43.000 ms | 0.60 | 24.93 | 66988 |
| zipfian | `rust_avx2` | PASS | `kernel_only` | `libdeflate` |  | 40.986 ms | 67.569 ms | 44.918 ms | 10.670 ms | 40.467 ms–41.237 ms | 0.62 | 25.58 | 71836 |
| low_entropy | `c_gcc_avx512` | PASS | `kernel_only` | `libdeflate` |  | 33.317 ms | 34.175 ms | 33.261 ms | 585.45 µs | 32.927 ms–33.457 ms | 0.76 | 31.47 | 65828 |
| random_walk | `cpp_clang` | PASS | `kernel_only` | `libdeflate` |  | 34.857 ms | 40.113 ms | 34.787 ms | 3.446 ms | 32.346 ms–37.205 ms | 0.73 | 30.08 | 66128 |
| zipfian | `rust_scalar` | PASS | `kernel_only` | `libdeflate` |  | 32.932 ms | 33.320 ms | 32.862 ms | 352.57 µs | 32.843 ms–33.069 ms | 0.77 | 31.84 | 71912 |
| low_entropy | `c_clang_avx512` | PASS | `kernel_only` | `libdeflate` |  | 33.933 ms | 36.324 ms | 32.801 ms | 3.403 ms | 30.250 ms–35.581 ms | 0.75 | 30.90 | 65912 |
| random_walk | `c_gcc_avx2` | PASS | `kernel_only` | `libdeflate` |  | 37.710 ms | 38.554 ms | 37.734 ms | 599.42 µs | 37.252 ms–38.215 ms | 0.67 | 27.81 | 64472 |
| low_entropy | `c_clang_avx2` | PASS | `kernel_only` | `libdeflate` |  | 28.452 ms | 30.332 ms | 28.791 ms | 1.098 ms | 28.276 ms–28.774 ms | 0.89 | 36.85 | 66004 |
| zipfian | `c_clang_autovec` | PASS | `kernel_only` | `libdeflate` |  | 35.426 ms | 37.867 ms | 35.595 ms | 1.546 ms | 34.579 ms–36.686 ms | 0.71 | 29.60 | 63876 |

### decompressor `rattle_zip`

| dataset | impl | status | timing_scope | decompressor | proved | p50 | p95 | mean | std | CI95 | GB/s | Mrows/s | VmHWM KiB |
|---|---|---|---|---|---|---:|---:|---:|---:|---|---:|---:|---:|
| splitmix64 | `rattle_scalar` | PASS | `kernel_only` | `rattle_zip` | True | 55.994 ms | 59.710 ms | 56.217 ms | 2.569 ms | 55.030 ms–58.203 ms | 0.45 | 18.73 | -1 |
| bursty_nulls | `rattle_simd` | PASS | `kernel_only` | `rattle_zip` | True | 27.622 ms | 40.720 ms | 30.631 ms | 6.050 ms | 26.097 ms–34.642 ms | 0.92 | 37.96 | -1 |
| sorted | `rattle_simd` | PASS | `kernel_only` | `rattle_zip` | True | 27.782 ms | 32.877 ms | 28.592 ms | 3.048 ms | 26.143 ms–31.706 ms | 0.91 | 37.74 | -1 |
| zipfian | `rattle_scalar` | PASS | `kernel_only` | `rattle_zip` | True | 24.182 ms | 25.019 ms | 24.381 ms | 489.31 µs | 23.974 ms–24.773 ms | 1.05 | 43.36 | -1 |
| bursty_nulls | `rattle_scalar` | PASS | `kernel_only` | `rattle_zip` | True | 35.186 ms | 36.687 ms | 31.520 ms | 4.925 ms | 25.873 ms–35.385 ms | 0.72 | 29.80 | -1 |
| low_entropy | `rattle_simd` | PASS | `kernel_only` | `rattle_zip` | True | 18.964 ms | 21.400 ms | 19.382 ms | 1.397 ms | 18.773 ms–19.654 ms | 1.33 | 55.29 | -1 |
| random_walk | `rattle_scalar` | PASS | `kernel_only` | `rattle_zip` | True | 22.490 ms | 23.810 ms | 22.724 ms | 519.38 µs | 22.401 ms–22.883 ms | 1.12 | 46.62 | -1 |
| random_walk | `rattle_simd` | PASS | `kernel_only` | `rattle_zip` | True | 21.424 ms | 40.328 ms | 25.844 ms | 8.872 ms | 21.345 ms–26.232 ms | 1.18 | 48.94 | -1 |
| sorted | `rattle_scalar` | PASS | `kernel_only` | `rattle_zip` | True | 36.674 ms | 54.101 ms | 38.195 ms | 8.534 ms | 34.277 ms–43.032 ms | 0.69 | 28.59 | -1 |
| zipfian | `rattle_simd` | PASS | `kernel_only` | `rattle_zip` | True | 24.269 ms | 26.171 ms | 24.582 ms | 887.90 µs | 23.915 ms–24.752 ms | 1.04 | 43.21 | -1 |
| low_entropy | `rattle_scalar` | PASS | `kernel_only` | `rattle_zip` | True | 18.966 ms | 23.043 ms | 19.750 ms | 2.143 ms | 18.569 ms–19.891 ms | 1.33 | 55.29 | -1 |
| splitmix64 | `rattle_simd` | PASS | `kernel_only` | `rattle_zip` | True | 29.001 ms | 36.887 ms | 30.691 ms | 4.611 ms | 28.837 ms–29.887 ms | 0.87 | 36.16 | -1 |

### decompressor `zlib`

| dataset | impl | status | timing_scope | decompressor | proved | p50 | p95 | mean | std | CI95 | GB/s | Mrows/s | VmHWM KiB |
|---|---|---|---|---|---|---:|---:|---:|---:|---|---:|---:|---:|
| splitmix64 | `engine_polars` | PASS | `kernel_only` | `zlib` |  | 319.685 ms | 433.728 ms | 330.203 ms | 56.375 ms | 293.176 ms–365.321 ms | 0.08 | 3.28 | 167192 |
| zipfian | `rust_scalar` | PASS | `kernel_only` | `zlib` |  | 81.218 ms | 94.461 ms | 84.653 ms | 6.172 ms | 80.087 ms–91.751 ms | 0.31 | 12.91 | 71656 |
| bursty_nulls | `c_gcc_avx2` | PASS | `kernel_only` | `zlib` |  | 87.591 ms | 88.642 ms | 87.775 ms | 607.41 µs | 87.416 ms–88.048 ms | 0.29 | 11.97 | 67072 |
| sorted | `c_clang_avx2` | PASS | `kernel_only` | `zlib` |  | 88.778 ms | 154.877 ms | 102.161 ms | 29.050 ms | 82.681 ms–107.626 ms | 0.28 | 11.81 | 66956 |
| bursty_nulls | `cpp_clang` | PASS | `kernel_only` | `zlib` |  | 93.129 ms | 161.208 ms | 105.247 ms | 25.945 ms | 90.294 ms–103.181 ms | 0.27 | 11.26 | 68800 |
| splitmix64 | `c_clang_autovec` | PASS | `kernel_only` | `zlib` |  | 90.846 ms | 202.527 ms | 115.469 ms | 46.103 ms | 88.784 ms–114.299 ms | 0.28 | 11.54 | 67876 |
| bursty_nulls | `engine_duckdb` | PASS | `kernel_only` | `zlib` |  | 1.174 s | 1.319 s | 1.180 s | 96.259 ms | 1.099 s–1.241 s | 0.02 | 0.89 | 186412 |
| low_entropy | `engine_pyarrow` | PASS | `kernel_only` | `zlib` |  | 101.347 ms | 147.787 ms | 109.745 ms | 22.731 ms | 97.512 ms–108.176 ms | 0.25 | 10.35 | 177292 |
| sorted | `engine_numpy` | PASS | `kernel_only` | `zlib` |  | 88.038 ms | 97.290 ms | 90.146 ms | 4.631 ms | 87.779 ms–89.392 ms | 0.29 | 11.91 | 163804 |
| random_walk | `cpp_clang` | PASS | `kernel_only` | `zlib` |  | 81.773 ms | 98.412 ms | 84.068 ms | 8.705 ms | 76.570 ms–91.225 ms | 0.31 | 12.82 | 66240 |
| random_walk | `engine_polars` | PASS | `kernel_only` | `zlib` |  | 295.657 ms | 414.611 ms | 314.311 ms | 68.232 ms | 274.233 ms–362.987 ms | 0.09 | 3.55 | 162236 |
| splitmix64 | `c_clang_avx512` | PASS | `kernel_only` | `zlib` |  | 90.767 ms | 98.922 ms | 92.537 ms | 4.717 ms | 89.468 ms–95.992 ms | 0.28 | 11.55 | 67960 |
| bursty_nulls | `engine_polars` | PASS | `kernel_only` | `zlib` |  | 271.106 ms | 374.264 ms | 296.139 ms | 53.232 ms | 258.906 ms–329.042 ms | 0.09 | 3.87 | 167044 |
| zipfian | `rust_avx512` | PASS | `kernel_only` | `zlib` |  | 92.410 ms | 105.622 ms | 91.774 ms | 9.968 ms | 81.263 ms–96.437 ms | 0.27 | 11.35 | 71824 |
| random_walk | `c_gcc_avx512` | PASS | `kernel_only` | `zlib` |  | 79.370 ms | 89.475 ms | 79.579 ms | 5.655 ms | 74.266 ms–81.465 ms | 0.32 | 13.21 | 64460 |
| zipfian | `c_clang_autovec` | PASS | `kernel_only` | `zlib` |  | 82.766 ms | 97.609 ms | 86.361 ms | 8.274 ms | 78.733 ms–93.688 ms | 0.31 | 12.67 | 63896 |
| low_entropy | `c_clang_avx2` | PASS | `kernel_only` | `zlib` |  | 69.532 ms | 79.712 ms | 71.837 ms | 5.572 ms | 66.350 ms–76.155 ms | 0.36 | 15.08 | 65868 |
| low_entropy | `c_clang_autovec` | PASS | `kernel_only` | `zlib` |  | 67.578 ms | 72.302 ms | 68.080 ms | 3.574 ms | 66.525 ms–68.038 ms | 0.37 | 15.52 | 65932 |
| sorted | `engine_polars` | PASS | `kernel_only` | `zlib` |  | 275.203 ms | 340.953 ms | 283.961 ms | 49.002 ms | 253.413 ms–326.955 ms | 0.09 | 3.81 | 167880 |
| random_walk | `engine_duckdb` | PASS | `kernel_only` | `zlib` |  | 1.127 s | 1.312 s | 1.151 s | 104.050 ms | 1.096 s–1.240 s | 0.02 | 0.93 | 185852 |
| low_entropy | `rust_avx2` | PASS | `kernel_only` | `zlib` |  | 67.571 ms | 90.202 ms | 71.902 ms | 8.706 ms | 67.020 ms–70.687 ms | 0.37 | 15.52 | 68560 |
| random_walk | `engine_pyarrow` | PASS | `kernel_only` | `zlib` |  | 101.985 ms | 109.565 ms | 103.530 ms | 3.960 ms | 101.445 ms–104.438 ms | 0.25 | 10.28 | 162568 |
| zipfian | `engine_numpy` | PASS | `kernel_only` | `zlib` |  | 115.272 ms | 120.204 ms | 109.484 ms | 10.398 ms | 96.923 ms–116.507 ms | 0.22 | 9.10 | 163756 |
| sorted | `rust_avx2` | PASS | `kernel_only` | `zlib` |  | 81.967 ms | 84.886 ms | 81.783 ms | 2.080 ms | 79.571 ms–83.175 ms | 0.31 | 12.79 | 71972 |
| sorted | `engine_pyarrow` | PASS | `kernel_only` | `zlib` |  | 131.666 ms | 170.067 ms | 135.836 ms | 17.838 ms | 127.075 ms–140.025 ms | 0.19 | 7.96 | 167344 |
| low_entropy | `cpp_clang` | PASS | `kernel_only` | `zlib` |  | 66.840 ms | 70.152 ms | 67.483 ms | 1.893 ms | 66.594 ms–67.757 ms | 0.38 | 15.69 | 67684 |
| random_walk | `c_gcc_autovec` | PASS | `kernel_only` | `zlib` |  | 78.468 ms | 80.844 ms | 77.856 ms | 2.508 ms | 75.467 ms–79.855 ms | 0.32 | 13.36 | 64412 |
| low_entropy | `engine_numpy` | PASS | `kernel_only` | `zlib` |  | 80.527 ms | 91.170 ms | 82.386 ms | 4.705 ms | 79.125 ms–82.139 ms | 0.31 | 13.02 | 160520 |
| zipfian | `c_clang_avx512` | PASS | `kernel_only` | `zlib` |  | 77.852 ms | 112.496 ms | 83.559 ms | 14.960 ms | 77.634 ms–78.017 ms | 0.32 | 13.47 | 64024 |
| splitmix64 | `engine_numpy` | PASS | `kernel_only` | `zlib` |  | 118.597 ms | 125.733 ms | 119.483 ms | 3.550 ms | 117.503 ms–119.936 ms | 0.21 | 8.84 | 167456 |
| random_walk | `engine_numpy` | PASS | `kernel_only` | `zlib` |  | 83.962 ms | 103.027 ms | 89.552 ms | 8.981 ms | 82.837 ms–97.101 ms | 0.30 | 12.49 | 162700 |
| splitmix64 | `c_gcc_avx2` | PASS | `kernel_only` | `zlib` |  | 90.489 ms | 104.020 ms | 93.738 ms | 6.760 ms | 88.384 ms–101.274 ms | 0.28 | 11.59 | 67996 |
| sorted | `rust_scalar` | PASS | `kernel_only` | `zlib` |  | 80.218 ms | 82.979 ms | 80.754 ms | 1.345 ms | 79.648 ms–81.397 ms | 0.32 | 13.07 | 71956 |
| low_entropy | `c_gcc_avx2` | PASS | `kernel_only` | `zlib` |  | 66.518 ms | 78.075 ms | 68.558 ms | 4.942 ms | 66.166 ms–67.919 ms | 0.38 | 15.76 | 65952 |
| bursty_nulls | `engine_numpy` | PASS | `kernel_only` | `zlib` |  | 113.985 ms | 122.174 ms | 115.228 ms | 4.046 ms | 113.003 ms–116.635 ms | 0.22 | 9.20 | 167128 |
| low_entropy | `engine_polars` | PASS | `kernel_only` | `zlib` |  | 288.912 ms | 368.965 ms | 301.973 ms | 39.197 ms | 273.606 ms–326.911 ms | 0.09 | 3.63 | 167252 |
| bursty_nulls | `c_gcc_avx512` | PASS | `kernel_only` | `zlib` |  | 87.352 ms | 94.283 ms | 88.403 ms | 3.960 ms | 86.876 ms–87.969 ms | 0.29 | 12.00 | 67012 |
| splitmix64 | `engine_duckdb` | PASS | `kernel_only` | `zlib` |  | 1.110 s | 1.192 s | 1.116 s | 50.367 ms | 1.081 s–1.136 s | 0.02 | 0.94 | 192468 |
| sorted | `cpp_clang` | PASS | `kernel_only` | `zlib` |  | 94.141 ms | 118.975 ms | 98.012 ms | 19.147 ms | 91.276 ms–96.163 ms | 0.27 | 11.14 | 68764 |
| splitmix64 | `rust_scalar` | PASS | `kernel_only` | `zlib` |  | 99.058 ms | 121.303 ms | 102.787 ms | 12.741 ms | 90.710 ms–112.044 ms | 0.26 | 10.59 | 75516 |
| random_walk | `c_clang_avx2` | PASS | `kernel_only` | `zlib` |  | 74.611 ms | 78.000 ms | 75.244 ms | 1.598 ms | 74.193 ms–76.566 ms | 0.34 | 14.05 | 64504 |
| bursty_nulls | `c_clang_avx2` | PASS | `kernel_only` | `zlib` |  | 101.351 ms | 103.290 ms | 96.627 ms | 7.244 ms | 88.034 ms–102.542 ms | 0.25 | 10.35 | 67056 |
| bursty_nulls | `rust_avx2` | PASS | `kernel_only` | `zlib` |  | 87.995 ms | 90.646 ms | 88.454 ms | 1.027 ms | 87.828 ms–88.738 ms | 0.29 | 11.92 | 75148 |
| sorted | `c_clang_avx512` | PASS | `kernel_only` | `zlib` |  | 89.816 ms | 91.150 ms | 87.686 ms | 4.869 ms | 89.099 ms–90.116 ms | 0.28 | 11.67 | 66932 |
| bursty_nulls | `c_clang_avx512` | PASS | `kernel_only` | `zlib` |  | 87.070 ms | 89.099 ms | 87.370 ms | 1.139 ms | 86.470 ms–88.296 ms | 0.29 | 12.04 | 66984 |
| splitmix64 | `engine_pyarrow` | PASS | `kernel_only` | `zlib` |  | 134.112 ms | 146.982 ms | 135.064 ms | 7.933 ms | 127.662 ms–141.435 ms | 0.19 | 7.82 | 170404 |
| random_walk | `rust_avx2` | PASS | `kernel_only` | `zlib` |  | 82.486 ms | 94.463 ms | 82.611 ms | 7.425 ms | 76.049 ms–89.672 ms | 0.31 | 12.71 | 70880 |
| low_entropy | `rust_avx512` | PASS | `kernel_only` | `zlib` |  | 75.023 ms | 79.262 ms | 74.665 ms | 3.856 ms | 73.635 ms–76.426 ms | 0.34 | 13.98 | 68300 |
| random_walk | `c_clang_avx512` | PASS | `kernel_only` | `zlib` |  | 74.297 ms | 78.944 ms | 75.496 ms | 2.042 ms | 73.859 ms–77.266 ms | 0.34 | 14.11 | 64496 |
| bursty_nulls | `rust_scalar` | PASS | `kernel_only` | `zlib` |  | 97.763 ms | 103.378 ms | 94.593 ms | 5.693 ms | 89.039 ms–97.967 ms | 0.26 | 10.73 | 75272 |
| bursty_nulls | `c_clang_autovec` | PASS | `kernel_only` | `zlib` |  | 93.007 ms | 133.636 ms | 99.846 ms | 16.063 ms | 91.392 ms–109.534 ms | 0.27 | 11.27 | 67156 |
| sorted | `rust_avx512` | PASS | `kernel_only` | `zlib` |  | 82.564 ms | 105.513 ms | 86.586 ms | 9.472 ms | 80.197 ms–90.833 ms | 0.31 | 12.70 | 72060 |
| low_entropy | `c_gcc_avx512` | PASS | `kernel_only` | `zlib` |  | 65.413 ms | 85.642 ms | 69.443 ms | 12.393 ms | 65.231 ms–65.797 ms | 0.39 | 16.03 | 65980 |
| sorted | `c_gcc_avx2` | PASS | `kernel_only` | `zlib` |  | 80.296 ms | 90.835 ms | 82.748 ms | 4.514 ms | 79.863 ms–84.277 ms | 0.32 | 13.06 | 66940 |
| bursty_nulls | `engine_pyarrow` | PASS | `kernel_only` | `zlib` |  | 167.869 ms | 238.664 ms | 179.136 ms | 35.094 ms | 159.637 ms–188.638 ms | 0.15 | 6.25 | 167364 |
| low_entropy | `engine_duckdb` | PASS | `kernel_only` | `zlib` |  | 1.226 s | 1.316 s | 1.214 s | 75.086 ms | 1.161 s–1.240 s | 0.02 | 0.86 | 201580 |
| random_walk | `rust_scalar` | PASS | `kernel_only` | `zlib` |  | 75.930 ms | 87.916 ms | 78.418 ms | 4.834 ms | 75.013 ms–81.591 ms | 0.33 | 13.81 | 70684 |
| zipfian | `c_gcc_avx2` | PASS | `kernel_only` | `zlib` |  | 80.107 ms | 87.163 ms | 81.488 ms | 3.116 ms | 79.453 ms–83.993 ms | 0.32 | 13.09 | 63864 |
| splitmix64 | `c_clang_avx2` | PASS | `kernel_only` | `zlib` |  | 97.373 ms | 100.245 ms | 94.647 ms | 5.717 ms | 87.254 ms–99.261 ms | 0.26 | 10.77 | 67880 |
| zipfian | `c_gcc_avx512` | PASS | `kernel_only` | `zlib` |  | 79.671 ms | 86.935 ms | 80.880 ms | 3.886 ms | 79.026 ms–80.960 ms | 0.32 | 13.16 | 63988 |
| zipfian | `engine_duckdb` | PASS | `kernel_only` | `zlib` |  | 1.247 s | 1.411 s | 1.247 s | 92.333 ms | 1.198 s–1.254 s | 0.02 | 0.84 | 176084 |
| zipfian | `c_clang_avx2` | PASS | `kernel_only` | `zlib` |  | 80.583 ms | 91.626 ms | 82.538 ms | 5.987 ms | 78.632 ms–84.610 ms | 0.31 | 13.01 | 63892 |
| zipfian | `c_gcc_autovec` | PASS | `kernel_only` | `zlib` |  | 95.299 ms | 102.326 ms | 95.232 ms | 5.208 ms | 92.306 ms–97.344 ms | 0.27 | 11.00 | 63920 |
| splitmix64 | `rust_avx2` | PASS | `kernel_only` | `zlib` |  | 91.701 ms | 116.161 ms | 96.508 ms | 12.100 ms | 88.731 ms–105.418 ms | 0.28 | 11.43 | 75452 |
| splitmix64 | `rust_avx512` | PASS | `kernel_only` | `zlib` |  | 105.528 ms | 110.804 ms | 105.820 ms | 4.388 ms | 104.219 ms–105.812 ms | 0.24 | 9.94 | 75408 |
| zipfian | `cpp_clang` | PASS | `kernel_only` | `zlib` |  | 78.693 ms | 83.446 ms | 79.581 ms | 1.987 ms | 78.241 ms–80.372 ms | 0.32 | 13.32 | 65672 |
| random_walk | `c_gcc_avx2` | PASS | `kernel_only` | `zlib` |  | 74.072 ms | 74.829 ms | 74.112 ms | 458.96 µs | 73.778 ms–74.307 ms | 0.34 | 14.16 | 64472 |
| random_walk | `c_clang_autovec` | PASS | `kernel_only` | `zlib` |  | 79.040 ms | 85.700 ms | 78.468 ms | 5.144 ms | 73.459 ms–82.096 ms | 0.32 | 13.27 | 64496 |
| zipfian | `engine_polars` | PASS | `kernel_only` | `zlib` |  | 292.516 ms | 357.431 ms | 304.027 ms | 29.160 ms | 283.994 ms–322.321 ms | 0.09 | 3.58 | 163684 |
| sorted | `c_gcc_autovec` | PASS | `kernel_only` | `zlib` |  | 91.006 ms | 94.900 ms | 91.366 ms | 1.849 ms | 90.379 ms–92.410 ms | 0.28 | 11.52 | 66948 |
| splitmix64 | `c_gcc_autovec` | PASS | `kernel_only` | `zlib` |  | 103.188 ms | 105.841 ms | 103.204 ms | 1.451 ms | 102.622 ms–103.526 ms | 0.25 | 10.16 | 67868 |
| low_entropy | `rust_scalar` | PASS | `kernel_only` | `zlib` |  | 70.311 ms | 84.827 ms | 74.342 ms | 6.840 ms | 68.796 ms–79.160 ms | 0.36 | 14.91 | 68368 |
| splitmix64 | `cpp_clang` | PASS | `kernel_only` | `zlib` |  | 91.154 ms | 103.691 ms | 93.007 ms | 5.822 ms | 88.437 ms–97.562 ms | 0.28 | 11.50 | 69752 |
| bursty_nulls | `rust_avx512` | PASS | `kernel_only` | `zlib` |  | 89.972 ms | 104.985 ms | 92.232 ms | 6.320 ms | 88.070 ms–91.045 ms | 0.28 | 11.65 | 75200 |
| low_entropy | `c_clang_avx512` | PASS | `kernel_only` | `zlib` |  | 65.796 ms | 75.812 ms | 67.766 ms | 3.862 ms | 65.552 ms–67.109 ms | 0.38 | 15.94 | 66036 |
| sorted | `c_clang_autovec` | PASS | `kernel_only` | `zlib` |  | 79.992 ms | 111.690 ms | 85.496 ms | 12.159 ms | 79.427 ms–85.572 ms | 0.32 | 13.11 | 66916 |
| low_entropy | `c_gcc_autovec` | PASS | `kernel_only` | `zlib` |  | 69.154 ms | 73.202 ms | 69.099 ms | 2.533 ms | 66.762 ms–70.826 ms | 0.37 | 15.16 | 66028 |
| sorted | `engine_duckdb` | PASS | `kernel_only` | `zlib` |  | 1.068 s | 1.214 s | 1.107 s | 61.246 ms | 1.065 s–1.135 s | 0.02 | 0.98 | 193504 |
| zipfian | `engine_pyarrow` | PASS | `kernel_only` | `zlib` |  | 140.342 ms | 158.561 ms | 141.149 ms | 12.759 ms | 132.577 ms–148.348 ms | 0.18 | 7.47 | 163668 |
| sorted | `c_gcc_avx512` | PASS | `kernel_only` | `zlib` |  | 85.136 ms | 90.368 ms | 84.624 ms | 4.784 ms | 80.458 ms–89.447 ms | 0.30 | 12.32 | 66976 |
| random_walk | `rust_avx512` | PASS | `kernel_only` | `zlib` |  | 78.646 ms | 83.535 ms | 79.008 ms | 2.594 ms | 77.242 ms–80.518 ms | 0.32 | 13.33 | 70736 |
| zipfian | `rust_avx2` | PASS | `kernel_only` | `zlib` |  | 83.229 ms | 96.024 ms | 84.800 ms | 5.897 ms | 80.855 ms–86.253 ms | 0.30 | 12.60 | 71644 |
| bursty_nulls | `c_gcc_autovec` | PASS | `kernel_only` | `zlib` |  | 107.413 ms | 108.544 ms | 106.936 ms | 1.741 ms | 106.252 ms–107.994 ms | 0.24 | 9.76 | 67056 |
| splitmix64 | `c_gcc_avx512` | PASS | `kernel_only` | `zlib` |  | 106.617 ms | 107.050 ms | 106.518 ms | 421.82 µs | 106.014 ms–106.826 ms | 0.24 | 9.83 | 67884 |

### decompressor `zlib-ng`

| dataset | impl | status | timing_scope | decompressor | proved | p50 | p95 | mean | std | CI95 | GB/s | Mrows/s | VmHWM KiB |
|---|---|---|---|---|---|---:|---:|---:|---:|---|---:|---:|---:|
| random_walk | `c_clang_avx2` | SKIPPED | `kernel_only` | `zlib-ng` |  | — | — | — | — | — |  |  | — |
| bursty_nulls | `rust_avx512` | SKIPPED | `kernel_only` | `zlib-ng` |  | — | — | — | — | — |  |  | — |
| splitmix64 | `c_clang_autovec` | SKIPPED | `kernel_only` | `zlib-ng` |  | — | — | — | — | — |  |  | — |
| zipfian | `c_clang_avx2` | SKIPPED | `kernel_only` | `zlib-ng` |  | — | — | — | — | — |  |  | — |
| sorted | `rust_avx2` | SKIPPED | `kernel_only` | `zlib-ng` |  | — | — | — | — | — |  |  | — |
| splitmix64 | `rust_avx512` | SKIPPED | `kernel_only` | `zlib-ng` |  | — | — | — | — | — |  |  | — |
| splitmix64 | `cpp_clang` | SKIPPED | `kernel_only` | `zlib-ng` |  | — | — | — | — | — |  |  | — |
| sorted | `rust_avx512` | SKIPPED | `kernel_only` | `zlib-ng` |  | — | — | — | — | — |  |  | — |
| bursty_nulls | `c_clang_avx512` | SKIPPED | `kernel_only` | `zlib-ng` |  | — | — | — | — | — |  |  | — |
| low_entropy | `c_gcc_autovec` | SKIPPED | `kernel_only` | `zlib-ng` |  | — | — | — | — | — |  |  | — |
| zipfian | `c_gcc_avx512` | SKIPPED | `kernel_only` | `zlib-ng` |  | — | — | — | — | — |  |  | — |
| zipfian | `rust_avx512` | SKIPPED | `kernel_only` | `zlib-ng` |  | — | — | — | — | — |  |  | — |
| sorted | `c_gcc_avx512` | SKIPPED | `kernel_only` | `zlib-ng` |  | — | — | — | — | — |  |  | — |
| sorted | `c_clang_autovec` | SKIPPED | `kernel_only` | `zlib-ng` |  | — | — | — | — | — |  |  | — |
| random_walk | `rust_scalar` | SKIPPED | `kernel_only` | `zlib-ng` |  | — | — | — | — | — |  |  | — |
| sorted | `cpp_clang` | SKIPPED | `kernel_only` | `zlib-ng` |  | — | — | — | — | — |  |  | — |
| low_entropy | `c_clang_avx2` | SKIPPED | `kernel_only` | `zlib-ng` |  | — | — | — | — | — |  |  | — |
| low_entropy | `c_gcc_avx512` | SKIPPED | `kernel_only` | `zlib-ng` |  | — | — | — | — | — |  |  | — |
| random_walk | `c_gcc_autovec` | SKIPPED | `kernel_only` | `zlib-ng` |  | — | — | — | — | — |  |  | — |
| low_entropy | `c_gcc_avx2` | SKIPPED | `kernel_only` | `zlib-ng` |  | — | — | — | — | — |  |  | — |
| low_entropy | `cpp_clang` | SKIPPED | `kernel_only` | `zlib-ng` |  | — | — | — | — | — |  |  | — |
| sorted | `c_clang_avx2` | SKIPPED | `kernel_only` | `zlib-ng` |  | — | — | — | — | — |  |  | — |
| bursty_nulls | `c_gcc_avx512` | SKIPPED | `kernel_only` | `zlib-ng` |  | — | — | — | — | — |  |  | — |
| random_walk | `rust_avx512` | SKIPPED | `kernel_only` | `zlib-ng` |  | — | — | — | — | — |  |  | — |
| splitmix64 | `c_gcc_avx2` | SKIPPED | `kernel_only` | `zlib-ng` |  | — | — | — | — | — |  |  | — |
| bursty_nulls | `c_gcc_avx2` | SKIPPED | `kernel_only` | `zlib-ng` |  | — | — | — | — | — |  |  | — |
| sorted | `c_clang_avx512` | SKIPPED | `kernel_only` | `zlib-ng` |  | — | — | — | — | — |  |  | — |
| splitmix64 | `rust_scalar` | SKIPPED | `kernel_only` | `zlib-ng` |  | — | — | — | — | — |  |  | — |
| bursty_nulls | `rust_avx2` | SKIPPED | `kernel_only` | `zlib-ng` |  | — | — | — | — | — |  |  | — |
| splitmix64 | `c_gcc_avx512` | SKIPPED | `kernel_only` | `zlib-ng` |  | — | — | — | — | — |  |  | — |
| random_walk | `c_gcc_avx512` | SKIPPED | `kernel_only` | `zlib-ng` |  | — | — | — | — | — |  |  | — |
| random_walk | `c_clang_autovec` | SKIPPED | `kernel_only` | `zlib-ng` |  | — | — | — | — | — |  |  | — |
| zipfian | `c_clang_avx512` | SKIPPED | `kernel_only` | `zlib-ng` |  | — | — | — | — | — |  |  | — |
| random_walk | `c_gcc_avx2` | SKIPPED | `kernel_only` | `zlib-ng` |  | — | — | — | — | — |  |  | — |
| zipfian | `c_clang_autovec` | SKIPPED | `kernel_only` | `zlib-ng` |  | — | — | — | — | — |  |  | — |
| splitmix64 | `c_clang_avx512` | SKIPPED | `kernel_only` | `zlib-ng` |  | — | — | — | — | — |  |  | — |
| low_entropy | `c_clang_avx512` | SKIPPED | `kernel_only` | `zlib-ng` |  | — | — | — | — | — |  |  | — |
| zipfian | `rust_scalar` | SKIPPED | `kernel_only` | `zlib-ng` |  | — | — | — | — | — |  |  | — |
| bursty_nulls | `rust_scalar` | SKIPPED | `kernel_only` | `zlib-ng` |  | — | — | — | — | — |  |  | — |
| random_walk | `cpp_clang` | SKIPPED | `kernel_only` | `zlib-ng` |  | — | — | — | — | — |  |  | — |
| sorted | `rust_scalar` | SKIPPED | `kernel_only` | `zlib-ng` |  | — | — | — | — | — |  |  | — |
| zipfian | `c_gcc_autovec` | SKIPPED | `kernel_only` | `zlib-ng` |  | — | — | — | — | — |  |  | — |
| splitmix64 | `c_clang_avx2` | SKIPPED | `kernel_only` | `zlib-ng` |  | — | — | — | — | — |  |  | — |
| low_entropy | `c_clang_autovec` | SKIPPED | `kernel_only` | `zlib-ng` |  | — | — | — | — | — |  |  | — |
| splitmix64 | `rust_avx2` | SKIPPED | `kernel_only` | `zlib-ng` |  | — | — | — | — | — |  |  | — |
| zipfian | `cpp_clang` | SKIPPED | `kernel_only` | `zlib-ng` |  | — | — | — | — | — |  |  | — |
| random_walk | `rust_avx2` | SKIPPED | `kernel_only` | `zlib-ng` |  | — | — | — | — | — |  |  | — |
| bursty_nulls | `c_gcc_autovec` | SKIPPED | `kernel_only` | `zlib-ng` |  | — | — | — | — | — |  |  | — |
| low_entropy | `rust_avx2` | SKIPPED | `kernel_only` | `zlib-ng` |  | — | — | — | — | — |  |  | — |
| low_entropy | `rust_avx512` | SKIPPED | `kernel_only` | `zlib-ng` |  | — | — | — | — | — |  |  | — |
| zipfian | `c_gcc_avx2` | SKIPPED | `kernel_only` | `zlib-ng` |  | — | — | — | — | — |  |  | — |
| splitmix64 | `c_gcc_autovec` | SKIPPED | `kernel_only` | `zlib-ng` |  | — | — | — | — | — |  |  | — |
| bursty_nulls | `c_clang_autovec` | SKIPPED | `kernel_only` | `zlib-ng` |  | — | — | — | — | — |  |  | — |
| low_entropy | `rust_scalar` | SKIPPED | `kernel_only` | `zlib-ng` |  | — | — | — | — | — |  |  | — |
| sorted | `c_gcc_avx2` | SKIPPED | `kernel_only` | `zlib-ng` |  | — | — | — | — | — |  |  | — |
| random_walk | `c_clang_avx512` | SKIPPED | `kernel_only` | `zlib-ng` |  | — | — | — | — | — |  |  | — |
| bursty_nulls | `c_clang_avx2` | SKIPPED | `kernel_only` | `zlib-ng` |  | — | — | — | — | — |  |  | — |
| zipfian | `rust_avx2` | SKIPPED | `kernel_only` | `zlib-ng` |  | — | — | — | — | — |  |  | — |
| sorted | `c_gcc_autovec` | SKIPPED | `kernel_only` | `zlib-ng` |  | — | — | — | — | — |  |  | — |
| bursty_nulls | `cpp_clang` | SKIPPED | `kernel_only` | `zlib-ng` |  | — | — | — | — | — |  |  | — |

## W1_numerical

| dataset | impl | status | timing_scope | decompressor | proved | p50 | p95 | mean | std | CI95 | GB/s | Mrows/s | VmHWM KiB |
|---|---|---|---|---|---|---:|---:|---:|---:|---|---:|---:|---:|
| splitmix64 | `engine_polars` | PASS | `kernel_only` | `none` |  | 4.843 ms | 5.002 ms | 4.832 ms | 143.04 µs | 4.670 ms–4.973 ms | 5.22 | 216.51 | 192856 |
| random_walk | `c_clang_autovec` | PASS | `kernel_only` | `none` |  | 852.89 µs | 1.192 ms | 927.27 µs | 248.68 µs | 844.29 µs–894.89 µs | 29.66 | 1229.44 | 70384 |
| random_walk | `rattle_scalar` | PASS | `kernel_only` | `none` | True | 1.107 ms | 1.145 ms | 1.102 ms | 31.29 µs | 1.076 ms–1.116 ms | 22.85 | 947.33 | -1 |
| sorted | `rattle_scalar` | PASS | `kernel_only` | `none` | True | 1.103 ms | 1.136 ms | 1.102 ms | 21.79 µs | 1.095 ms–1.114 ms | 22.94 | 950.95 | -1 |
| zipfian | `rust_avx512` | PASS | `kernel_only` | `none` |  | 934.06 µs | 962.16 µs | 930.94 µs | 21.47 µs | 924.89 µs–934.80 µs | 27.08 | 1122.60 | 71976 |
| low_entropy | `rattle_simd` | PASS | `kernel_only` | `none` | True | 7.106 ms | 7.459 ms | 7.094 ms | 214.39 µs | 6.998 ms–7.132 ms | 3.56 | 147.57 | -1 |
| bursty_nulls | `c_clang_avx512` | PASS | `kernel_only` | `none` |  | 853.68 µs | 878.94 µs | 858.05 µs | 15.73 µs | 845.18 µs–873.66 µs | 29.63 | 1228.31 | 72684 |
| random_walk | `engine_pyarrow` | PASS | `kernel_only` | `none` |  | 8.399 ms | 9.338 ms | 8.565 ms | 531.68 µs | 8.325 ms–8.792 ms | 3.01 | 124.85 | 213016 |
| bursty_nulls | `rust_avx2` | PASS | `kernel_only` | `none` |  | 835.66 µs | 874.28 µs | 840.17 µs | 16.36 µs | 827.28 µs–844.39 µs | 30.27 | 1254.78 | 75412 |
| bursty_nulls | `engine_polars` | PASS | `kernel_only` | `none` |  | 5.281 ms | 6.176 ms | 5.402 ms | 396.21 µs | 5.180 ms–5.554 ms | 4.79 | 198.56 | 192784 |
| splitmix64 | `rattle_simd` | PASS | `kernel_only` | `none` | True | 6.668 ms | 7.651 ms | 6.857 ms | 389.90 µs | 6.583 ms–7.128 ms | 3.79 | 157.25 | -1 |
| bursty_nulls | `rattle_simd` | PASS | `kernel_only` | `none` | True | 7.181 ms | 8.225 ms | 7.392 ms | 456.37 µs | 7.133 ms–7.606 ms | 3.52 | 146.01 | -1 |
| sorted | `engine_duckdb` | PASS | `kernel_only` | `none` |  | 72.864 ms | 78.307 ms | 72.341 ms | 4.973 ms | 68.060 ms–76.531 ms | 0.35 | 14.39 | 243960 |
| splitmix64 | `c_clang_avx512` | PASS | `kernel_only` | `none` |  | 848.50 µs | 865.26 µs | 851.95 µs | 7.94 µs | 845.57 µs–856.50 µs | 29.81 | 1235.80 | 72752 |
| low_entropy | `rust_avx512` | PASS | `kernel_only` | `none` |  | 943.60 µs | 1.014 ms | 939.62 µs | 43.18 µs | 895.86 µs–967.08 µs | 26.81 | 1111.25 | 68428 |
| splitmix64 | `c_clang_autovec` | PASS | `kernel_only` | `none` |  | 835.38 µs | 956.82 µs | 862.08 µs | 54.23 µs | 828.65 µs–874.79 µs | 30.28 | 1255.21 | 72752 |
| sorted | `engine_numpy` | PASS | `kernel_only` | `none` |  | 6.790 ms | 7.599 ms | 6.874 ms | 406.74 µs | 6.606 ms–7.164 ms | 3.73 | 154.42 | 163636 |
| splitmix64 | `rust_avx2` | PASS | `kernel_only` | `none` |  | 859.36 µs | 873.45 µs | 858.62 µs | 9.01 µs | 849.13 µs–863.39 µs | 29.44 | 1220.18 | 75600 |
| zipfian | `engine_pyarrow` | PASS | `kernel_only` | `none` |  | 5.958 ms | 6.564 ms | 6.034 ms | 260.61 µs | 5.857 ms–5.996 ms | 4.25 | 175.99 | 206424 |
| sorted | `c_gcc_autovec` | PASS | `kernel_only` | `none` |  | 865.39 µs | 1.237 ms | 941.13 µs | 158.18 µs | 859.77 µs–926.25 µs | 29.23 | 1211.67 | 71028 |
| random_walk | `engine_duckdb` | PASS | `kernel_only` | `none` |  | 69.688 ms | 78.685 ms | 70.362 ms | 5.732 ms | 64.718 ms–73.488 ms | 0.36 | 15.05 | 248420 |
| bursty_nulls | `c_clang_autovec` | PASS | `kernel_only` | `none` |  | 895.09 µs | 952.46 µs | 901.04 µs | 28.33 µs | 882.50 µs–903.41 µs | 28.26 | 1171.47 | 72600 |
| bursty_nulls | `cpp_clang` | PASS | `kernel_only` | `none` |  | 894.78 µs | 1.886 ms | 1.100 ms | 778.61 µs | 856.42 µs–925.86 µs | 28.27 | 1171.88 | 74336 |
| random_walk | `c_clang_avx512` | PASS | `kernel_only` | `none` |  | 849.35 µs | 863.50 µs | 847.26 µs | 11.24 µs | 837.70 µs–856.97 µs | 29.78 | 1234.57 | 70352 |
| splitmix64 | `engine_pyarrow` | PASS | `kernel_only` | `none` |  | 5.132 ms | 5.547 ms | 5.203 ms | 206.29 µs | 5.057 ms–5.250 ms | 4.93 | 204.31 | 208252 |
| low_entropy | `c_clang_avx2` | PASS | `kernel_only` | `none` |  | 859.03 µs | 881.21 µs | 862.16 µs | 11.00 µs | 853.18 µs–868.88 µs | 29.45 | 1220.65 | 69244 |
| splitmix64 | `rust_avx512` | PASS | `kernel_only` | `none` |  | 912.14 µs | 943.81 µs | 915.74 µs | 15.02 µs | 909.32 µs–916.98 µs | 27.73 | 1149.58 | 75544 |
| splitmix64 | `c_gcc_avx512` | PASS | `kernel_only` | `none` |  | 901.11 µs | 938.22 µs | 901.05 µs | 26.47 µs | 889.64 µs–905.36 µs | 28.07 | 1163.65 | 72768 |
| random_walk | `c_gcc_avx2` | PASS | `kernel_only` | `none` |  | 863.49 µs | 898.95 µs | 869.45 µs | 16.99 µs | 857.06 µs–875.85 µs | 29.30 | 1214.35 | 70408 |
| bursty_nulls | `c_clang_avx2` | PASS | `kernel_only` | `none` |  | 837.87 µs | 875.14 µs | 842.13 µs | 18.98 µs | 828.64 µs–843.95 µs | 30.19 | 1251.48 | 72644 |
| bursty_nulls | `engine_pyarrow` | PASS | `kernel_only` | `none` |  | 5.678 ms | 6.715 ms | 5.870 ms | 439.23 µs | 5.546 ms–5.980 ms | 4.46 | 184.69 | 215244 |
| zipfian | `rattle_scalar` | PASS | `kernel_only` | `none` | True | 1.031 ms | 1.055 ms | 1.035 ms | 13.47 µs | 1.024 ms–1.044 ms | 24.53 | 1016.59 | -1 |
| low_entropy | `engine_pyarrow` | PASS | `kernel_only` | `none` |  | 5.292 ms | 5.538 ms | 5.323 ms | 134.69 µs | 5.227 ms–5.424 ms | 4.78 | 198.15 | 216860 |
| splitmix64 | `engine_duckdb` | PASS | `kernel_only` | `none` |  | 76.181 ms | 99.773 ms | 81.978 ms | 12.276 ms | 72.234 ms–92.483 ms | 0.33 | 13.76 | 255820 |
| bursty_nulls | `c_gcc_autovec` | PASS | `kernel_only` | `none` |  | 856.36 µs | 869.73 µs | 855.56 µs | 9.32 µs | 845.23 µs–863.32 µs | 29.54 | 1224.46 | 72636 |
| zipfian | `engine_numpy` | PASS | `kernel_only` | `none` |  | 4.887 ms | 6.023 ms | 5.129 ms | 635.20 µs | 4.847 ms–5.056 ms | 5.18 | 214.58 | 163680 |
| sorted | `c_gcc_avx512` | PASS | `kernel_only` | `none` |  | 849.66 µs | 878.73 µs | 855.56 µs | 11.60 µs | 848.45 µs–854.97 µs | 29.77 | 1234.12 | 70912 |
| sorted | `rust_avx2` | PASS | `kernel_only` | `none` |  | 853.77 µs | 893.38 µs | 863.11 µs | 18.75 µs | 852.45 µs–864.53 µs | 29.63 | 1228.17 | 72044 |
| bursty_nulls | `engine_numpy` | PASS | `kernel_only` | `none` |  | 5.087 ms | 9.231 ms | 5.734 ms | 1.475 ms | 5.053 ms–5.144 ms | 4.97 | 206.13 | 167312 |
| bursty_nulls | `rust_avx512` | PASS | `kernel_only` | `none` |  | 875.97 µs | 905.28 µs | 882.05 µs | 14.22 µs | 872.33 µs–886.25 µs | 28.88 | 1197.04 | 75376 |
| splitmix64 | `c_gcc_autovec` | PASS | `kernel_only` | `none` |  | 842.28 µs | 882.02 µs | 851.53 µs | 15.18 µs | 841.56 µs–853.91 µs | 30.03 | 1244.92 | 72780 |
| sorted | `c_clang_avx2` | PASS | `kernel_only` | `none` |  | 1.107 ms | 1.159 ms | 1.115 ms | 25.59 µs | 1.106 ms–1.138 ms | 22.86 | 947.46 | 71012 |
| splitmix64 | `rattle_scalar` | PASS | `kernel_only` | `none` | True | 1.337 ms | 1.353 ms | 1.334 ms | 15.30 µs | 1.320 ms–1.344 ms | 18.92 | 784.11 | -1 |
| zipfian | `c_clang_autovec` | PASS | `kernel_only` | `none` |  | 896.11 µs | 1.037 ms | 924.74 µs | 55.06 µs | 891.68 µs–928.86 µs | 28.23 | 1170.14 | 70916 |
| random_walk | `rust_scalar` | PASS | `kernel_only` | `none` |  | 864.97 µs | 882.77 µs | 868.62 µs | 9.44 µs | 860.48 µs–877.88 µs | 29.25 | 1212.28 | 70924 |
| low_entropy | `c_gcc_avx2` | PASS | `kernel_only` | `none` |  | 913.40 µs | 1.056 ms | 929.83 µs | 67.70 µs | 888.03 µs–925.30 µs | 27.70 | 1147.99 | 69232 |
| sorted | `cpp_clang` | PASS | `kernel_only` | `none` |  | 888.91 µs | 943.38 µs | 894.05 µs | 30.28 µs | 863.82 µs–911.68 µs | 28.46 | 1179.63 | 72708 |
| bursty_nulls | `c_gcc_avx512` | PASS | `kernel_only` | `none` |  | 919.41 µs | 942.64 µs | 919.26 µs | 18.78 µs | 903.95 µs–936.42 µs | 27.51 | 1140.49 | 72680 |
| bursty_nulls | `c_gcc_avx2` | PASS | `kernel_only` | `none` |  | 857.93 µs | 876.86 µs | 861.99 µs | 9.63 µs | 856.78 µs–868.99 µs | 29.49 | 1222.21 | 72636 |
| sorted | `engine_polars` | PASS | `kernel_only` | `none` |  | 5.064 ms | 5.935 ms | 5.182 ms | 439.95 µs | 4.925 ms–5.375 ms | 5.00 | 207.08 | 191164 |
| splitmix64 | `c_gcc_avx2` | PASS | `kernel_only` | `none` |  | 836.47 µs | 878.32 µs | 843.50 µs | 15.91 µs | 833.59 µs–846.42 µs | 30.24 | 1253.58 | 72792 |
| random_walk | `c_gcc_avx512` | PASS | `kernel_only` | `none` |  | 919.55 µs | 958.96 µs | 914.59 µs | 34.38 µs | 886.33 µs–954.49 µs | 27.51 | 1140.31 | 70440 |
| random_walk | `engine_polars` | PASS | `kernel_only` | `none` |  | 6.341 ms | 11.368 ms | 7.329 ms | 4.091 ms | 5.987 ms–6.599 ms | 3.99 | 165.38 | 190620 |
| low_entropy | `cpp_clang` | PASS | `kernel_only` | `none` |  | 1.126 ms | 1.219 ms | 1.084 ms | 117.82 µs | 1.032 ms–1.180 ms | 22.47 | 931.29 | 71072 |
| low_entropy | `c_clang_avx512` | PASS | `kernel_only` | `none` |  | 884.57 µs | 919.76 µs | 885.77 µs | 21.59 µs | 865.64 µs–896.89 µs | 28.60 | 1185.41 | 69356 |
| random_walk | `engine_numpy` | PASS | `kernel_only` | `none` |  | 5.608 ms | 6.400 ms | 5.738 ms | 401.05 µs | 5.553 ms–5.715 ms | 4.51 | 186.97 | 163080 |
| sorted | `rust_scalar` | PASS | `kernel_only` | `none` |  | 874.60 µs | 904.55 µs | 877.44 µs | 17.00 µs | 864.50 µs–886.02 µs | 28.92 | 1198.92 | 72064 |
| random_walk | `rust_avx2` | PASS | `kernel_only` | `none` |  | 852.71 µs | 3.883 ms | 1.337 ms | 1.389 ms | 849.47 µs–862.22 µs | 29.67 | 1229.69 | 70916 |
| zipfian | `engine_polars` | PASS | `kernel_only` | `none` |  | 5.841 ms | 6.719 ms | 5.830 ms | 519.16 µs | 5.371 ms–6.006 ms | 4.33 | 179.53 | 191064 |
| sorted | `engine_pyarrow` | PASS | `kernel_only` | `none` |  | 5.385 ms | 5.869 ms | 5.482 ms | 218.33 µs | 5.349 ms–5.495 ms | 4.70 | 194.71 | 218436 |
| low_entropy | `engine_numpy` | PASS | `kernel_only` | `none` |  | 5.149 ms | 5.609 ms | 5.206 ms | 218.26 µs | 5.033 ms–5.396 ms | 4.91 | 203.63 | 161972 |
| random_walk | `c_clang_avx2` | PASS | `kernel_only` | `none` |  | 976.46 µs | 1.000 ms | 980.86 µs | 11.71 µs | 970.17 µs–988.07 µs | 25.91 | 1073.85 | 70320 |
| random_walk | `cpp_clang` | PASS | `kernel_only` | `none` |  | 1.059 ms | 1.087 ms | 1.062 ms | 14.07 µs | 1.052 ms–1.066 ms | 23.89 | 990.32 | 72124 |
| sorted | `c_clang_autovec` | PASS | `kernel_only` | `none` |  | 886.43 µs | 918.11 µs | 890.60 µs | 15.30 µs | 881.95 µs–898.59 µs | 28.54 | 1182.93 | 70944 |
| bursty_nulls | `rust_scalar` | PASS | `kernel_only` | `none` |  | 862.83 µs | 881.58 µs | 865.08 µs | 10.48 µs | 857.07 µs–868.68 µs | 29.32 | 1215.28 | 75296 |
| bursty_nulls | `rattle_scalar` | PASS | `kernel_only` | `none` | True | 897.69 µs | 1.013 ms | 923.57 µs | 83.13 µs | 894.28 µs–912.85 µs | 28.18 | 1168.08 | -1 |
| zipfian | `engine_duckdb` | PASS | `kernel_only` | `none` |  | 99.626 ms | 110.982 ms | 97.046 ms | 10.867 ms | 88.560 ms–103.439 ms | 0.25 | 10.53 | 247964 |
| random_walk | `rust_avx512` | PASS | `kernel_only` | `none` |  | 911.66 µs | 928.92 µs | 907.98 µs | 14.75 µs | 893.49 µs–920.11 µs | 27.75 | 1150.18 | 70816 |
| zipfian | `c_gcc_avx512` | PASS | `kernel_only` | `none` |  | 916.99 µs | 952.65 µs | 918.69 µs | 20.32 µs | 905.19 µs–928.55 µs | 27.59 | 1143.50 | 70852 |
| low_entropy | `c_gcc_autovec` | PASS | `kernel_only` | `none` |  | 990.63 µs | 1.067 ms | 994.72 µs | 39.66 µs | 974.91 µs–1.005 ms | 25.54 | 1058.50 | 69256 |
| zipfian | `c_gcc_autovec` | PASS | `kernel_only` | `none` |  | 920.15 µs | 1.172 ms | 970.56 µs | 120.42 µs | 908.85 µs–989.36 µs | 27.49 | 1139.57 | 70972 |
| zipfian | `rattle_simd` | PASS | `kernel_only` | `none` | True | 7.504 ms | 8.348 ms | 7.676 ms | 354.00 µs | 7.461 ms–7.955 ms | 3.37 | 139.73 | -1 |
| zipfian | `c_clang_avx2` | PASS | `kernel_only` | `none` |  | 930.49 µs | 1.040 ms | 943.00 µs | 64.96 µs | 904.47 µs–946.03 µs | 27.19 | 1126.90 | 70804 |
| sorted | `c_gcc_avx2` | PASS | `kernel_only` | `none` |  | 1.060 ms | 1.223 ms | 1.060 ms | 120.44 µs | 915.50 µs–1.188 ms | 23.86 | 988.84 | 70936 |
| splitmix64 | `cpp_clang` | PASS | `kernel_only` | `none` |  | 882.59 µs | 999.75 µs | 906.67 µs | 77.45 µs | 878.29 µs–900.29 µs | 28.66 | 1188.07 | 74520 |
| low_entropy | `rattle_scalar` | PASS | `kernel_only` | `none` | True | 1.378 ms | 1.410 ms | 1.365 ms | 44.71 µs | 1.328 ms–1.393 ms | 18.36 | 761.14 | -1 |
| splitmix64 | `c_clang_avx2` | PASS | `kernel_only` | `none` |  | 912.13 µs | 996.96 µs | 925.32 µs | 45.49 µs | 890.36 µs–927.15 µs | 27.73 | 1149.59 | 72736 |
| splitmix64 | `engine_numpy` | PASS | `kernel_only` | `none` |  | 5.820 ms | 6.485 ms | 5.866 ms | 386.30 µs | 5.542 ms–6.122 ms | 4.35 | 180.16 | 167452 |
| low_entropy | `engine_duckdb` | PASS | `kernel_only` | `none` |  | 81.492 ms | 133.051 ms | 87.350 ms | 22.662 ms | 73.501 ms–95.690 ms | 0.31 | 12.87 | 244372 |
| sorted | `rust_avx512` | PASS | `kernel_only` | `none` |  | 904.28 µs | 928.78 µs | 909.07 µs | 12.52 µs | 898.09 µs–920.20 µs | 27.97 | 1159.56 | 72040 |
| bursty_nulls | `engine_duckdb` | PASS | `kernel_only` | `none` |  | 67.219 ms | 78.062 ms | 69.186 ms | 6.363 ms | 64.539 ms–72.269 ms | 0.38 | 15.60 | 248056 |
| low_entropy | `c_clang_autovec` | PASS | `kernel_only` | `none` |  | 888.70 µs | 940.72 µs | 891.00 µs | 30.22 µs | 866.93 µs–896.85 µs | 28.47 | 1179.91 | 69220 |
| zipfian | `c_gcc_avx2` | PASS | `kernel_only` | `none` |  | 824.15 µs | 874.18 µs | 835.10 µs | 20.56 µs | 821.62 µs–857.08 µs | 30.69 | 1272.32 | 70880 |
| low_entropy | `rust_avx2` | PASS | `kernel_only` | `none` |  | 850.51 µs | 870.71 µs | 854.37 µs | 10.90 µs | 848.76 µs–856.54 µs | 29.74 | 1232.87 | 68476 |
| zipfian | `rust_avx2` | PASS | `kernel_only` | `none` |  | 887.24 µs | 948.01 µs | 893.16 µs | 33.03 µs | 868.51 µs–919.90 µs | 28.51 | 1181.85 | 71936 |
| low_entropy | `c_gcc_avx512` | PASS | `kernel_only` | `none` |  | 876.89 µs | 1.085 ms | 918.43 µs | 84.46 µs | 867.20 µs–931.34 µs | 28.85 | 1195.78 | 69292 |
| low_entropy | `rust_scalar` | PASS | `kernel_only` | `none` |  | 857.38 µs | 879.48 µs | 859.15 µs | 11.34 µs | 847.92 µs–860.45 µs | 29.51 | 1223.01 | 68696 |
| splitmix64 | `rust_scalar` | PASS | `kernel_only` | `none` |  | 908.66 µs | 1.966 ms | 1.111 ms | 694.71 µs | 889.05 µs–943.69 µs | 27.84 | 1153.98 | 75528 |
| sorted | `rattle_simd` | PASS | `kernel_only` | `none` | True | 6.655 ms | 7.326 ms | 6.781 ms | 296.91 µs | 6.574 ms–6.920 ms | 3.80 | 157.56 | -1 |
| zipfian | `c_clang_avx512` | PASS | `kernel_only` | `none` |  | 885.55 µs | 938.23 µs | 890.14 µs | 33.67 µs | 872.70 µs–914.76 µs | 28.57 | 1184.10 | 70912 |
| low_entropy | `engine_polars` | PASS | `kernel_only` | `none` |  | 5.589 ms | 5.775 ms | 5.530 ms | 207.78 µs | 5.331 ms–5.679 ms | 4.53 | 187.61 | 189128 |
| sorted | `c_clang_avx512` | PASS | `kernel_only` | `none` |  | 855.40 µs | 874.12 µs | 856.05 µs | 11.68 µs | 845.00 µs–868.50 µs | 29.57 | 1225.84 | 70936 |
| zipfian | `cpp_clang` | PASS | `kernel_only` | `none` |  | 868.11 µs | 892.55 µs | 870.70 µs | 13.94 µs | 864.12 µs–878.02 µs | 29.14 | 1207.88 | 72692 |
| random_walk | `rattle_simd` | PASS | `kernel_only` | `none` | True | 7.228 ms | 7.947 ms | 7.332 ms | 426.61 µs | 6.962 ms–7.594 ms | 3.50 | 145.08 | -1 |
| zipfian | `rust_scalar` | PASS | `kernel_only` | `none` |  | 935.18 µs | 986.86 µs | 922.20 µs | 44.00 µs | 871.79 µs–951.49 µs | 27.05 | 1121.25 | 71972 |
| random_walk | `c_gcc_autovec` | PASS | `kernel_only` | `none` |  | 981.32 µs | 1.064 ms | 998.13 µs | 41.44 µs | 969.85 µs–1.036 ms | 25.78 | 1068.53 | 70380 |

## W2_filter

| dataset | impl | status | timing_scope | decompressor | proved | p50 | p95 | mean | std | CI95 | GB/s | Mrows/s | VmHWM KiB |
|---|---|---|---|---|---|---:|---:|---:|---:|---|---:|---:|---:|
| random_walk | `c_gcc_avx512` | PASS | `kernel_only` | `none` |  | 382.49 µs | 396.92 µs | 365.77 µs | 27.71 µs | 343.06 µs–389.45 µs | 66.14 | 2741.45 | 62528 |
| splitmix64 | `engine_pyarrow` | PASS | `kernel_only` | `none` |  | 1.658 ms | 1.709 ms | 1.662 ms | 33.98 µs | 1.647 ms–1.686 ms | 15.26 | 632.58 | 167516 |
| splitmix64 | `c_clang_autovec` | PASS | `kernel_only` | `none` |  | 1.339 ms | 1.450 ms | 1.351 ms | 53.56 µs | 1.324 ms–1.347 ms | 18.89 | 782.84 | 65212 |
| bursty_nulls | `c_gcc_autovec` | PASS | `kernel_only` | `none` |  | 1.103 ms | 1.157 ms | 1.108 ms | 23.88 µs | 1.089 ms–1.114 ms | 22.94 | 950.93 | 64892 |
| random_walk | `c_clang_autovec` | PASS | `kernel_only` | `none` |  | 763.50 µs | 1.001 ms | 806.12 µs | 92.87 µs | 754.47 µs–780.71 µs | 33.13 | 1373.38 | 62532 |
| low_entropy | `engine_pyarrow` | PASS | `kernel_only` | `none` |  | 1.520 ms | 1.624 ms | 1.532 ms | 50.48 µs | 1.490 ms–1.572 ms | 16.64 | 689.64 | 160112 |
| zipfian | `c_gcc_avx512` | PASS | `kernel_only` | `none` |  | 367.50 µs | 435.88 µs | 378.17 µs | 30.82 µs | 359.98 µs–373.56 µs | 68.84 | 2853.27 | 63564 |
| low_entropy | `rattle_scalar` | PASS | `kernel_only` | `none` | True | 856.35 µs | 960.21 µs | 869.04 µs | 50.14 µs | 839.54 µs–881.39 µs | 29.54 | 1224.47 | -1 |
| low_entropy | `engine_polars` | PASS | `kernel_only` | `none` |  | 6.214 ms | 7.412 ms | 6.360 ms | 608.82 µs | 5.975 ms–6.760 ms | 4.07 | 168.75 | 189452 |
| bursty_nulls | `c_clang_avx512` | PASS | `kernel_only` | `none` |  | 326.83 µs | 346.62 µs | 330.74 µs | 9.07 µs | 325.92 µs–332.13 µs | 77.40 | 3208.30 | 64996 |
| splitmix64 | `c_gcc_autovec` | PASS | `kernel_only` | `none` |  | 1.139 ms | 1.418 ms | 1.188 ms | 122.02 µs | 1.120 ms–1.210 ms | 22.20 | 920.33 | 65148 |
| random_walk | `cpp_clang` | PASS | `kernel_only` | `none` |  | 900.41 µs | 932.80 µs | 900.93 µs | 25.81 µs | 887.59 µs–904.86 µs | 28.09 | 1164.56 | 64328 |
| splitmix64 | `engine_numpy` | PASS | `kernel_only` | `none` |  | 3.511 ms | 3.574 ms | 3.512 ms | 46.03 µs | 3.466 ms–3.549 ms | 7.20 | 298.62 | 167464 |
| splitmix64 | `c_clang_avx2` | PASS | `kernel_only` | `none` |  | 1.312 ms | 1.352 ms | 1.314 ms | 22.40 µs | 1.298 ms–1.324 ms | 19.27 | 798.95 | 65164 |
| splitmix64 | `rattle_scalar` | PASS | `kernel_only` | `none` | True | 7.479 ms | 7.998 ms | 7.520 ms | 284.87 µs | 7.354 ms–7.639 ms | 3.38 | 140.21 | -1 |
| zipfian | `rust_avx2` | PASS | `kernel_only` | `none` |  | 1.445 ms | 1.482 ms | 1.450 ms | 19.56 µs | 1.436 ms–1.462 ms | 17.51 | 725.62 | 71864 |
| low_entropy | `engine_duckdb` | PASS | `kernel_only` | `none` |  | 23.531 ms | 34.474 ms | 25.216 ms | 4.975 ms | 21.776 ms–27.557 ms | 1.08 | 44.56 | 203848 |
| sorted | `rattle_scalar` | PASS | `kernel_only` | `none` | True | 943.92 µs | 1.114 ms | 955.64 µs | 86.20 µs | 876.47 µs–1.012 ms | 26.80 | 1110.87 | -1 |
| low_entropy | `engine_numpy` | PASS | `kernel_only` | `none` |  | 2.024 ms | 2.209 ms | 2.054 ms | 86.86 µs | 2.014 ms–2.076 ms | 12.50 | 518.04 | 160428 |
| low_entropy | `c_clang_avx512` | PASS | `kernel_only` | `none` |  | 374.78 µs | 410.86 µs | 382.42 µs | 14.23 µs | 374.28 µs–376.69 µs | 67.50 | 2797.87 | 63924 |
| low_entropy | `c_gcc_avx2` | PASS | `kernel_only` | `none` |  | 761.82 µs | 903.24 µs | 794.21 µs | 83.14 µs | 747.82 µs–803.30 µs | 33.21 | 1376.41 | 63900 |
| splitmix64 | `rattle_simd` | PASS | `kernel_only` | `none` | True | 6.562 ms | 8.785 ms | 6.282 ms | 2.020 ms | 4.446 ms–7.994 ms | 3.86 | 159.80 | -1 |
| zipfian | `cpp_clang` | PASS | `kernel_only` | `none` |  | 969.38 µs | 1.524 ms | 1.139 ms | 267.05 µs | 933.61 µs–1.461 ms | 26.10 | 1081.70 | 65392 |
| zipfian | `c_gcc_autovec` | PASS | `kernel_only` | `none` |  | 1.912 ms | 2.387 ms | 1.816 ms | 503.34 µs | 1.469 ms–2.064 ms | 13.23 | 548.41 | 63624 |
| bursty_nulls | `rust_avx2` | PASS | `kernel_only` | `none` |  | 986.23 µs | 999.50 µs | 986.19 µs | 7.47 µs | 979.60 µs–988.57 µs | 25.65 | 1063.22 | 75360 |
| low_entropy | `c_clang_autovec` | PASS | `kernel_only` | `none` |  | 1.455 ms | 1.659 ms | 1.413 ms | 188.65 µs | 1.304 ms–1.511 ms | 17.38 | 720.60 | 63948 |
| sorted | `c_gcc_autovec` | PASS | `kernel_only` | `none` |  | 1.125 ms | 1.438 ms | 1.196 ms | 205.13 µs | 1.114 ms–1.156 ms | 22.48 | 931.70 | 64884 |
| bursty_nulls | `engine_pyarrow` | PASS | `kernel_only` | `none` |  | 1.669 ms | 1.747 ms | 1.671 ms | 59.82 µs | 1.624 ms–1.714 ms | 15.16 | 628.36 | 167144 |
| zipfian | `c_clang_autovec` | PASS | `kernel_only` | `none` |  | 763.26 µs | 786.93 µs | 769.30 µs | 9.97 µs | 762.45 µs–775.75 µs | 33.14 | 1373.82 | 63636 |
| bursty_nulls | `engine_polars` | PASS | `kernel_only` | `none` |  | 3.120 ms | 5.044 ms | 3.521 ms | 1.392 ms | 3.029 ms–3.398 ms | 8.11 | 336.06 | 167160 |
| sorted | `engine_duckdb` | PASS | `kernel_only` | `none` |  | 11.101 ms | 11.626 ms | 11.147 ms | 285.19 µs | 10.912 ms–11.343 ms | 2.28 | 94.46 | 193016 |
| bursty_nulls | `engine_duckdb` | PASS | `kernel_only` | `none` |  | 6.660 ms | 7.881 ms | 6.828 ms | 501.44 µs | 6.624 ms–6.764 ms | 3.80 | 157.43 | 179904 |
| bursty_nulls | `rattle_scalar` | PASS | `kernel_only` | `none` | True | 5.034 ms | 5.089 ms | 5.040 ms | 28.63 µs | 5.021 ms–5.057 ms | 5.03 | 208.31 | -1 |
| bursty_nulls | `c_clang_avx2` | PASS | `kernel_only` | `none` |  | 999.23 µs | 1.020 ms | 999.89 µs | 12.94 µs | 987.91 µs–1.001 ms | 25.32 | 1049.38 | 65036 |
| sorted | `c_gcc_avx2` | PASS | `kernel_only` | `none` |  | 476.28 µs | 498.41 µs | 477.81 µs | 12.91 µs | 468.20 µs–486.11 µs | 53.11 | 2201.59 | 64820 |
| low_entropy | `c_gcc_avx512` | PASS | `kernel_only` | `none` |  | 363.77 µs | 379.16 µs | 367.28 µs | 6.72 µs | 362.99 µs–375.51 µs | 69.54 | 2882.55 | 63956 |
| low_entropy | `c_clang_avx2` | PASS | `kernel_only` | `none` |  | 549.11 µs | 673.06 µs | 570.55 µs | 53.46 µs | 539.63 µs–568.81 µs | 46.07 | 1909.60 | 63972 |
| bursty_nulls | `rust_avx512` | PASS | `kernel_only` | `none` |  | 328.54 µs | 353.96 µs | 333.18 µs | 11.08 µs | 328.08 µs–329.25 µs | 77.00 | 3191.67 | 75328 |
| zipfian | `rust_scalar` | PASS | `kernel_only` | `none` |  | 1.524 ms | 3.405 ms | 1.928 ms | 1.569 ms | 1.507 ms–1.530 ms | 16.60 | 688.22 | 71808 |
| sorted | `c_gcc_avx512` | PASS | `kernel_only` | `none` |  | 448.19 µs | 499.87 µs | 450.36 µs | 26.90 µs | 444.91 µs–455.88 µs | 56.44 | 2339.59 | 64824 |
| zipfian | `engine_polars` | PASS | `kernel_only` | `none` |  | 4.771 ms | 5.168 ms | 4.764 ms | 275.30 µs | 4.615 ms–4.871 ms | 5.30 | 219.76 | 164116 |
| low_entropy | `rattle_simd` | PASS | `kernel_only` | `none` | True | 3.347 ms | 3.770 ms | 3.464 ms | 195.29 µs | 3.303 ms–3.588 ms | 7.56 | 313.30 | -1 |
| random_walk | `engine_polars` | PASS | `kernel_only` | `none` |  | 1.483 ms | 1.633 ms | 1.509 ms | 102.39 µs | 1.459 ms–1.525 ms | 17.05 | 706.91 | 162756 |
| random_walk | `rust_avx2` | PASS | `kernel_only` | `none` |  | 338.55 µs | 368.34 µs | 340.48 µs | 17.97 µs | 326.29 µs–345.29 µs | 74.72 | 3097.26 | 70776 |
| splitmix64 | `c_gcc_avx2` | PASS | `kernel_only` | `none` |  | 1.298 ms | 1.329 ms | 1.304 ms | 18.67 µs | 1.293 ms–1.319 ms | 19.49 | 807.93 | 65228 |
| bursty_nulls | `c_clang_autovec` | PASS | `kernel_only` | `none` |  | 781.17 µs | 845.23 µs | 791.53 µs | 36.84 µs | 758.94 µs–812.23 µs | 32.38 | 1342.32 | 64992 |
| bursty_nulls | `engine_numpy` | PASS | `kernel_only` | `none` |  | 2.969 ms | 3.002 ms | 2.917 ms | 145.08 µs | 2.933 ms–2.986 ms | 8.52 | 353.22 | 167056 |
| splitmix64 | `rust_avx2` | PASS | `kernel_only` | `none` |  | 1.521 ms | 1.586 ms | 1.516 ms | 65.11 µs | 1.509 ms–1.568 ms | 16.64 | 689.61 | 75516 |
| random_walk | `engine_numpy` | PASS | `kernel_only` | `none` |  | 1.304 ms | 2.044 ms | 1.436 ms | 598.54 µs | 1.269 ms–1.335 ms | 19.39 | 803.93 | 162580 |
| bursty_nulls | `cpp_clang` | PASS | `kernel_only` | `none` |  | 1.470 ms | 2.190 ms | 1.595 ms | 325.38 µs | 1.456 ms–1.488 ms | 17.21 | 713.51 | 66644 |
| splitmix64 | `cpp_clang` | PASS | `kernel_only` | `none` |  | 1.473 ms | 1.490 ms | 1.470 ms | 13.72 µs | 1.458 ms–1.481 ms | 17.18 | 712.05 | 67048 |
| splitmix64 | `c_clang_avx512` | PASS | `kernel_only` | `none` |  | 344.66 µs | 418.70 µs | 361.77 µs | 39.44 µs | 335.57 µs–393.20 µs | 73.40 | 3042.34 | 65176 |
| random_walk | `rust_scalar` | PASS | `kernel_only` | `none` |  | 1.525 ms | 1.841 ms | 1.586 ms | 185.80 µs | 1.503 ms–1.567 ms | 16.58 | 687.42 | 70872 |
| splitmix64 | `c_gcc_avx512` | PASS | `kernel_only` | `none` |  | 292.50 µs | 326.49 µs | 300.26 µs | 12.87 µs | 291.93 µs–300.75 µs | 86.49 | 3584.94 | 65336 |
| zipfian | `rattle_scalar` | PASS | `kernel_only` | `none` | True | 4.576 ms | 4.650 ms | 4.584 ms | 41.45 µs | 4.554 ms–4.613 ms | 5.53 | 229.17 | -1 |
| sorted | `c_clang_autovec` | PASS | `kernel_only` | `none` |  | 789.41 µs | 1.016 ms | 829.39 µs | 105.82 µs | 761.46 µs–808.37 µs | 32.05 | 1328.30 | 64780 |
| sorted | `c_clang_avx2` | PASS | `kernel_only` | `none` |  | 456.56 µs | 618.66 µs | 494.53 µs | 78.31 µs | 428.36 µs–550.39 µs | 55.41 | 2296.67 | 64876 |
| splitmix64 | `rust_avx512` | PASS | `kernel_only` | `none` |  | 383.37 µs | 547.95 µs | 416.33 µs | 70.25 µs | 358.86 µs–479.56 µs | 65.99 | 2735.14 | 75472 |
| sorted | `cpp_clang` | PASS | `kernel_only` | `none` |  | 896.21 µs | 1.192 ms | 959.08 µs | 150.86 µs | 891.75 µs–930.74 µs | 28.23 | 1170.02 | 66600 |
| low_entropy | `c_gcc_autovec` | PASS | `kernel_only` | `none` |  | 1.136 ms | 1.271 ms | 1.159 ms | 76.59 µs | 1.121 ms–1.152 ms | 22.27 | 922.93 | 63932 |
| zipfian | `rattle_simd` | PASS | `kernel_only` | `none` | True | 5.018 ms | 5.318 ms | 5.090 ms | 142.70 µs | 4.980 ms–5.202 ms | 5.04 | 208.96 | -1 |
| sorted | `engine_numpy` | PASS | `kernel_only` | `none` |  | 1.356 ms | 1.396 ms | 1.364 ms | 21.05 µs | 1.351 ms–1.387 ms | 18.65 | 773.11 | 163964 |
| sorted | `rust_scalar` | PASS | `kernel_only` | `none` |  | 1.522 ms | 1.555 ms | 1.525 ms | 16.29 µs | 1.512 ms–1.528 ms | 16.62 | 688.87 | 72108 |
| zipfian | `engine_pyarrow` | PASS | `kernel_only` | `none` |  | 2.805 ms | 4.302 ms | 2.989 ms | 674.46 µs | 2.743 ms–3.037 ms | 9.02 | 373.81 | 163728 |
| zipfian | `c_gcc_avx2` | PASS | `kernel_only` | `none` |  | 1.420 ms | 1.780 ms | 1.493 ms | 247.50 µs | 1.410 ms–1.450 ms | 17.82 | 738.45 | 63628 |
| random_walk | `rattle_simd` | PASS | `kernel_only` | `none` | True | 2.968 ms | 3.003 ms | 2.972 ms | 17.00 µs | 2.962 ms–2.984 ms | 8.52 | 353.26 | -1 |
| zipfian | `rust_avx512` | PASS | `kernel_only` | `none` |  | 510.25 µs | 551.45 µs | 516.41 µs | 18.93 µs | 503.50 µs–525.45 µs | 49.58 | 2055.01 | 71944 |
| random_walk | `rattle_scalar` | PASS | `kernel_only` | `none` | True | 1.114 ms | 1.578 ms | 1.204 ms | 375.25 µs | 1.091 ms–1.129 ms | 22.71 | 941.51 | -1 |
| splitmix64 | `rust_scalar` | PASS | `kernel_only` | `none` |  | 2.472 ms | 2.621 ms | 2.275 ms | 441.13 µs | 2.431 ms–2.600 ms | 10.23 | 424.16 | 75520 |
| bursty_nulls | `c_gcc_avx512` | PASS | `kernel_only` | `none` |  | 358.49 µs | 379.30 µs | 361.44 µs | 7.72 µs | 357.88 µs–360.71 µs | 70.57 | 2925.00 | 64944 |
| low_entropy | `rust_scalar` | PASS | `kernel_only` | `none` |  | 1.741 ms | 1.956 ms | 1.721 ms | 166.39 µs | 1.569 ms–1.869 ms | 14.53 | 602.38 | 68504 |
| zipfian | `engine_duckdb` | PASS | `kernel_only` | `none` |  | 13.849 ms | 19.526 ms | 14.892 ms | 2.830 ms | 13.355 ms–15.045 ms | 1.83 | 75.71 | 183552 |
| sorted | `rattle_simd` | PASS | `kernel_only` | `none` | True | 3.342 ms | 3.434 ms | 3.325 ms | 98.66 µs | 3.271 ms–3.366 ms | 7.57 | 313.77 | -1 |
| random_walk | `c_gcc_autovec` | PASS | `kernel_only` | `none` |  | 1.988 ms | 2.055 ms | 1.984 ms | 70.26 µs | 1.946 ms–2.050 ms | 12.73 | 527.55 | 62488 |
| splitmix64 | `engine_polars` | PASS | `kernel_only` | `none` |  | 3.604 ms | 3.749 ms | 3.567 ms | 153.47 µs | 3.405 ms–3.658 ms | 7.02 | 290.99 | 167552 |
| random_walk | `c_clang_avx2` | PASS | `kernel_only` | `none` |  | 352.86 µs | 435.64 µs | 373.75 µs | 35.45 µs | 349.33 µs–389.43 µs | 71.69 | 2971.69 | 62488 |
| zipfian | `engine_numpy` | PASS | `kernel_only` | `none` |  | 3.677 ms | 5.370 ms | 3.998 ms | 1.071 ms | 3.638 ms–3.746 ms | 6.88 | 285.17 | 163676 |
| low_entropy | `rust_avx512` | PASS | `kernel_only` | `none` |  | 436.89 µs | 452.88 µs | 439.49 µs | 7.99 µs | 436.27 µs–437.47 µs | 57.90 | 2400.09 | 68520 |
| random_walk | `rust_avx512` | PASS | `kernel_only` | `none` |  | 365.58 µs | 400.81 µs | 370.56 µs | 14.28 µs | 360.27 µs–374.73 µs | 69.20 | 2868.26 | 70928 |
| random_walk | `c_gcc_avx2` | PASS | `kernel_only` | `none` |  | 326.80 µs | 339.77 µs | 327.83 µs | 8.00 µs | 319.52 µs–333.45 µs | 77.41 | 3208.63 | 62484 |
| zipfian | `c_clang_avx2` | PASS | `kernel_only` | `none` |  | 1.418 ms | 1.435 ms | 1.416 ms | 14.95 µs | 1.407 ms–1.421 ms | 17.84 | 739.56 | 63644 |
| sorted | `rust_avx2` | PASS | `kernel_only` | `none` |  | 427.72 µs | 567.58 µs | 479.40 µs | 74.40 µs | 412.51 µs–558.53 µs | 59.14 | 2451.55 | 72036 |
| random_walk | `engine_pyarrow` | PASS | `kernel_only` | `none` |  | 1.135 ms | 1.175 ms | 1.129 ms | 38.03 µs | 1.128 ms–1.153 ms | 22.28 | 923.61 | 162320 |
| low_entropy | `cpp_clang` | PASS | `kernel_only` | `none` |  | 905.39 µs | 987.17 µs | 920.66 µs | 39.09 µs | 893.25 µs–935.10 µs | 27.94 | 1158.15 | 65692 |
| sorted | `rust_avx512` | PASS | `kernel_only` | `none` |  | 386.30 µs | 424.03 µs | 394.30 µs | 15.99 µs | 380.97 µs–410.06 µs | 65.49 | 2714.42 | 72044 |
| sorted | `engine_polars` | PASS | `kernel_only` | `none` |  | 4.378 ms | 8.894 ms | 5.171 ms | 1.964 ms | 4.175 ms–4.856 ms | 5.78 | 239.54 | 182080 |
| sorted | `engine_pyarrow` | PASS | `kernel_only` | `none` |  | 1.466 ms | 1.860 ms | 1.525 ms | 166.29 µs | 1.437 ms–1.527 ms | 17.26 | 715.37 | 163876 |
| bursty_nulls | `rust_scalar` | PASS | `kernel_only` | `none` |  | 1.549 ms | 1.665 ms | 1.560 ms | 74.18 µs | 1.515 ms–1.580 ms | 16.33 | 676.76 | 75468 |
| bursty_nulls | `rattle_simd` | PASS | `kernel_only` | `none` | True | 3.657 ms | 3.807 ms | 3.676 ms | 84.98 µs | 3.632 ms–3.673 ms | 6.92 | 286.74 | -1 |
| low_entropy | `rust_avx2` | PASS | `kernel_only` | `none` |  | 801.97 µs | 882.84 µs | 802.63 µs | 54.45 µs | 792.79 µs–836.47 µs | 31.54 | 1307.51 | 68620 |
| splitmix64 | `engine_duckdb` | PASS | `kernel_only` | `none` |  | 11.084 ms | 18.558 ms | 12.294 ms | 4.510 ms | 10.691 ms–11.574 ms | 2.28 | 94.60 | 181628 |
| random_walk | `c_clang_avx512` | PASS | `kernel_only` | `none` |  | 312.90 µs | 5.530 ms | 1.113 ms | 2.248 ms | 299.36 µs–326.06 µs | 80.85 | 3351.16 | 62440 |
| sorted | `c_clang_avx512` | PASS | `kernel_only` | `none` |  | 370.47 µs | 500.53 µs | 399.40 µs | 98.21 µs | 369.51 µs–377.54 µs | 68.28 | 2830.42 | 64828 |
| zipfian | `c_clang_avx512` | PASS | `kernel_only` | `none` |  | 400.84 µs | 419.74 µs | 402.93 µs | 9.66 µs | 395.21 µs–405.86 µs | 63.11 | 2615.97 | 63576 |
| random_walk | `engine_duckdb` | PASS | `kernel_only` | `none` |  | 6.441 ms | 7.176 ms | 5.992 ms | 1.025 ms | 4.827 ms–6.670 ms | 3.93 | 162.80 | 175744 |
| bursty_nulls | `c_gcc_avx2` | PASS | `kernel_only` | `none` |  | 1.140 ms | 2.092 ms | 1.345 ms | 627.19 µs | 1.120 ms–1.260 ms | 22.19 | 919.82 | 64968 |

## W4_reduction

| dataset | impl | status | timing_scope | decompressor | proved | p50 | p95 | mean | std | CI95 | GB/s | Mrows/s | VmHWM KiB |
|---|---|---|---|---|---|---:|---:|---:|---:|---|---:|---:|---:|
| splitmix64 | `rattle_scalar` | PASS | `kernel_only` | `none` | True | 2.449 ms | 2.545 ms | 2.461 ms | 45.56 µs | 2.434 ms–2.456 ms | 10.33 | 428.24 | -1 |
| bursty_nulls | `engine_polars` | PASS | `kernel_only` | `none` |  | 3.442 ms | 3.961 ms | 3.529 ms | 231.10 µs | 3.400 ms–3.551 ms | 7.35 | 304.66 | 168208 |
| splitmix64 | `c_gcc_avx512` | PASS | `kernel_only` | `none` |  | 289.24 µs | 340.85 µs | 303.83 µs | 24.46 µs | 285.34 µs–321.56 µs | 87.46 | 3625.32 | 64516 |
| sorted | `rattle_simd` | PASS | `kernel_only` | `none` | True | 2.540 ms | 3.151 ms | 2.645 ms | 299.46 µs | 2.527 ms–2.605 ms | 9.96 | 412.83 | -1 |
| low_entropy | `engine_duckdb` | PASS | `kernel_only` | `none` |  | 8.811 ms | 9.067 ms | 8.485 ms | 798.70 µs | 8.736 ms–8.873 ms | 2.87 | 119.00 | 178408 |
| splitmix64 | `rust_scalar` | PASS | `kernel_only` | `none` |  | 6.161 ms | 9.115 ms | 6.658 ms | 1.229 ms | 6.120 ms–6.282 ms | 4.11 | 170.19 | 75512 |
| sorted | `c_clang_avx2` | PASS | `kernel_only` | `none` |  | 1.343 ms | 1.458 ms | 1.357 ms | 66.52 µs | 1.309 ms–1.397 ms | 18.84 | 780.84 | 62796 |
| bursty_nulls | `c_gcc_avx2` | PASS | `kernel_only` | `none` |  | 1.587 ms | 1.672 ms | 1.606 ms | 44.77 µs | 1.583 ms–1.611 ms | 15.94 | 660.64 | 64484 |
| zipfian | `c_gcc_avx2` | PASS | `kernel_only` | `none` |  | 1.629 ms | 1.851 ms | 1.673 ms | 89.95 µs | 1.604 ms–1.736 ms | 15.53 | 643.57 | 62712 |
| low_entropy | `engine_pyarrow` | PASS | `kernel_only` | `none` |  | 2.306 ms | 2.356 ms | 2.305 ms | 48.68 µs | 2.289 ms–2.323 ms | 10.97 | 454.67 | 160404 |
| zipfian | `engine_polars` | PASS | `kernel_only` | `none` |  | 2.840 ms | 3.725 ms | 2.985 ms | 443.98 µs | 2.800 ms–2.974 ms | 8.91 | 369.21 | 163400 |
| zipfian | `rattle_scalar` | PASS | `kernel_only` | `none` | True | 2.605 ms | 3.721 ms | 2.856 ms | 535.14 µs | 2.548 ms–3.060 ms | 9.71 | 402.59 | -1 |
| random_walk | `c_clang_avx512` | PASS | `kernel_only` | `none` |  | 318.48 µs | 337.46 µs | 322.75 µs | 8.94 µs | 316.19 µs–333.42 µs | 79.43 | 3292.44 | 62164 |
| bursty_nulls | `c_clang_avx512` | PASS | `kernel_only` | `none` |  | 348.91 µs | 366.05 µs | 350.38 µs | 10.52 µs | 346.32 µs–357.50 µs | 72.50 | 3005.27 | 64572 |
| low_entropy | `rust_avx512` | PASS | `kernel_only` | `none` |  | 445.72 µs | 462.23 µs | 448.32 µs | 7.67 µs | 444.07 µs–454.69 µs | 56.75 | 2352.52 | 68544 |
| bursty_nulls | `cpp_clang` | PASS | `kernel_only` | `none` |  | 4.402 ms | 4.445 ms | 4.399 ms | 35.51 µs | 4.380 ms–4.419 ms | 5.75 | 238.19 | 66220 |
| zipfian | `c_clang_avx2` | PASS | `kernel_only` | `none` |  | 1.343 ms | 1.520 ms | 1.354 ms | 105.35 µs | 1.259 ms–1.405 ms | 18.84 | 780.81 | 62660 |
| low_entropy | `rust_scalar` | PASS | `kernel_only` | `none` |  | 3.074 ms | 3.150 ms | 3.016 ms | 211.27 µs | 3.059 ms–3.127 ms | 8.23 | 341.07 | 68496 |
| bursty_nulls | `rust_avx512` | PASS | `kernel_only` | `none` |  | 443.97 µs | 8.477 ms | 1.519 ms | 2.828 ms | 440.44 µs–472.40 µs | 56.98 | 2361.80 | 75352 |
| sorted | `engine_polars` | PASS | `kernel_only` | `none` |  | 3.350 ms | 3.442 ms | 3.265 ms | 160.87 µs | 3.162 ms–3.386 ms | 7.55 | 312.96 | 176312 |
| sorted | `engine_numpy` | PASS | `kernel_only` | `none` |  | 4.975 ms | 10.065 ms | 6.461 ms | 2.439 ms | 4.589 ms–8.531 ms | 5.09 | 210.78 | 163524 |
| sorted | `c_gcc_avx2` | PASS | `kernel_only` | `none` |  | 2.344 ms | 3.489 ms | 2.419 ms | 718.17 µs | 1.720 ms–2.930 ms | 10.79 | 447.38 | 62764 |
| sorted | `c_gcc_avx512` | PASS | `kernel_only` | `none` |  | 293.66 µs | 314.20 µs | 298.59 µs | 8.31 µs | 292.40 µs–304.88 µs | 86.14 | 3570.67 | 62784 |
| random_walk | `rust_scalar` | PASS | `kernel_only` | `none` |  | 1.602 ms | 3.185 ms | 1.866 ms | 765.68 µs | 1.589 ms–1.625 ms | 15.79 | 654.50 | 70924 |
| zipfian | `cpp_clang` | PASS | `kernel_only` | `none` |  | 2.503 ms | 2.524 ms | 2.501 ms | 20.97 µs | 2.493 ms–2.522 ms | 10.11 | 418.93 | 64440 |
| zipfian | `engine_duckdb` | PASS | `kernel_only` | `none` |  | 7.995 ms | 8.711 ms | 8.003 ms | 546.48 µs | 7.561 ms–8.497 ms | 3.16 | 131.15 | 172660 |
| sorted | `engine_duckdb` | PASS | `kernel_only` | `none` |  | 5.038 ms | 5.359 ms | 5.066 ms | 177.02 µs | 4.973 ms–5.107 ms | 5.02 | 208.11 | 172432 |
| low_entropy | `c_clang_autovec` | PASS | `kernel_only` | `none` |  | 2.332 ms | 3.132 ms | 2.407 ms | 485.36 µs | 2.156 ms–2.395 ms | 10.85 | 449.64 | 61064 |
| splitmix64 | `engine_pyarrow` | PASS | `kernel_only` | `none` |  | 3.490 ms | 3.838 ms | 3.561 ms | 220.56 µs | 3.477 ms–3.571 ms | 7.25 | 300.44 | 167484 |
| bursty_nulls | `rust_avx2` | PASS | `kernel_only` | `none` |  | 1.380 ms | 1.684 ms | 1.453 ms | 155.77 µs | 1.316 ms–1.575 ms | 18.33 | 759.80 | 75536 |
| zipfian | `engine_pyarrow` | PASS | `kernel_only` | `none` |  | 1.696 ms | 1.733 ms | 1.684 ms | 38.11 µs | 1.653 ms–1.711 ms | 14.91 | 618.23 | 163748 |
| sorted | `c_gcc_autovec` | PASS | `kernel_only` | `none` |  | 1.421 ms | 1.462 ms | 1.427 ms | 22.86 µs | 1.406 ms–1.441 ms | 17.80 | 737.73 | 62716 |
| random_walk | `c_gcc_avx512` | PASS | `kernel_only` | `none` |  | 325.40 µs | 345.84 µs | 330.18 µs | 10.21 µs | 322.79 µs–337.76 µs | 77.74 | 3222.40 | 62300 |
| splitmix64 | `engine_duckdb` | PASS | `kernel_only` | `none` |  | 6.630 ms | 8.428 ms | 6.905 ms | 776.06 µs | 6.522 ms–7.046 ms | 3.82 | 158.15 | 182156 |
| bursty_nulls | `rust_scalar` | PASS | `kernel_only` | `none` |  | 4.854 ms | 5.484 ms | 4.965 ms | 267.60 µs | 4.808 ms–4.914 ms | 5.21 | 216.03 | 75500 |
| bursty_nulls | `engine_duckdb` | PASS | `kernel_only` | `none` |  | 5.065 ms | 5.223 ms | 5.084 ms | 75.58 µs | 5.038 ms–5.103 ms | 4.99 | 207.01 | 174244 |
| zipfian | `rattle_simd` | PASS | `kernel_only` | `none` | True | 4.980 ms | 5.124 ms | 4.601 ms | 796.63 µs | 4.487 ms–5.021 ms | 5.08 | 210.54 | -1 |
| random_walk | `c_gcc_avx2` | PASS | `kernel_only` | `none` |  | 1.594 ms | 1.635 ms | 1.599 ms | 18.38 µs | 1.587 ms–1.607 ms | 15.87 | 657.90 | 62172 |
| random_walk | `rattle_simd` | PASS | `kernel_only` | `none` | True | 2.501 ms | 2.856 ms | 2.571 ms | 281.27 µs | 2.485 ms–2.521 ms | 10.11 | 419.21 | -1 |
| sorted | `cpp_clang` | PASS | `kernel_only` | `none` |  | 1.471 ms | 1.740 ms | 1.520 ms | 186.89 µs | 1.451 ms–1.483 ms | 17.20 | 712.85 | 64596 |
| low_entropy | `engine_polars` | PASS | `kernel_only` | `none` |  | 4.441 ms | 4.875 ms | 4.459 ms | 288.67 µs | 4.284 ms–4.571 ms | 5.70 | 236.13 | 178812 |
| zipfian | `c_clang_autovec` | PASS | `kernel_only` | `none` |  | 2.502 ms | 2.889 ms | 2.564 ms | 149.82 µs | 2.466 ms–2.629 ms | 10.11 | 419.03 | 62640 |
| random_walk | `c_clang_autovec` | PASS | `kernel_only` | `none` |  | 1.509 ms | 1.845 ms | 1.566 ms | 191.06 µs | 1.496 ms–1.522 ms | 16.76 | 694.84 | 62132 |
| low_entropy | `c_gcc_avx512` | PASS | `kernel_only` | `none` |  | 425.33 µs | 441.43 µs | 427.33 µs | 7.41 µs | 423.41 µs–429.54 µs | 59.48 | 2465.34 | 61064 |
| low_entropy | `c_gcc_autovec` | PASS | `kernel_only` | `none` |  | 1.514 ms | 1.659 ms | 1.538 ms | 55.58 µs | 1.505 ms–1.556 ms | 16.71 | 692.69 | 61108 |
| zipfian | `c_clang_avx512` | PASS | `kernel_only` | `none` |  | 275.76 µs | 296.24 µs | 279.45 µs | 7.57 µs | 275.52 µs–279.36 µs | 91.74 | 3802.52 | 62732 |
| sorted | `rattle_scalar` | PASS | `kernel_only` | `none` | True | 2.976 ms | 5.110 ms | 3.367 ms | 1.027 ms | 2.552 ms–3.892 ms | 8.50 | 352.31 | -1 |
| splitmix64 | `cpp_clang` | PASS | `kernel_only` | `none` |  | 5.569 ms | 5.822 ms | 5.403 ms | 524.61 µs | 5.101 ms–5.796 ms | 4.54 | 188.28 | 66328 |
| bursty_nulls | `engine_numpy` | PASS | `kernel_only` | `none` |  | 6.634 ms | 8.385 ms | 7.126 ms | 908.26 µs | 6.325 ms–8.227 ms | 3.81 | 158.06 | 167124 |
| sorted | `c_clang_autovec` | PASS | `kernel_only` | `none` |  | 2.709 ms | 2.770 ms | 2.694 ms | 67.02 µs | 2.651 ms–2.731 ms | 9.34 | 387.05 | 62700 |
| zipfian | `rust_scalar` | PASS | `kernel_only` | `none` |  | 3.163 ms | 3.236 ms | 3.174 ms | 40.86 µs | 3.158 ms–3.190 ms | 8.00 | 331.55 | 71948 |
| random_walk | `engine_duckdb` | PASS | `kernel_only` | `none` |  | 6.294 ms | 6.668 ms | 6.359 ms | 192.96 µs | 6.269 ms–6.429 ms | 4.02 | 166.60 | 172284 |
| random_walk | `c_clang_avx2` | PASS | `kernel_only` | `none` |  | 1.462 ms | 1.703 ms | 1.472 ms | 157.65 µs | 1.357 ms–1.631 ms | 17.31 | 717.33 | 62256 |
| bursty_nulls | `rattle_scalar` | PASS | `kernel_only` | `none` | True | 2.616 ms | 3.287 ms | 2.741 ms | 274.76 µs | 2.560 ms–2.967 ms | 9.67 | 400.83 | -1 |
| splitmix64 | `engine_numpy` | PASS | `kernel_only` | `none` |  | 8.701 ms | 11.248 ms | 9.243 ms | 978.92 µs | 8.620 ms–9.300 ms | 2.91 | 120.51 | 167376 |
| random_walk | `engine_pyarrow` | PASS | `kernel_only` | `none` |  | 1.465 ms | 1.494 ms | 1.464 ms | 22.25 µs | 1.438 ms–1.481 ms | 17.27 | 715.93 | 162552 |
| bursty_nulls | `c_gcc_autovec` | PASS | `kernel_only` | `none` |  | 6.021 ms | 7.743 ms | 6.402 ms | 925.64 µs | 5.926 ms–6.337 ms | 4.20 | 174.16 | 64384 |
| splitmix64 | `rust_avx2` | PASS | `kernel_only` | `none` |  | 1.294 ms | 1.775 ms | 1.384 ms | 198.62 µs | 1.274 ms–1.339 ms | 19.55 | 810.32 | 75452 |
| bursty_nulls | `c_clang_autovec` | PASS | `kernel_only` | `none` |  | 4.324 ms | 4.670 ms | 4.375 ms | 160.99 µs | 4.305 ms–4.370 ms | 5.85 | 242.50 | 64444 |
| sorted | `rust_scalar` | PASS | `kernel_only` | `none` |  | 1.780 ms | 1.931 ms | 1.778 ms | 86.72 µs | 1.696 ms–1.853 ms | 14.22 | 589.24 | 72048 |
| splitmix64 | `c_gcc_autovec` | PASS | `kernel_only` | `none` |  | 5.799 ms | 6.455 ms | 5.932 ms | 294.50 µs | 5.724 ms–5.997 ms | 4.36 | 180.82 | 64496 |
| bursty_nulls | `engine_pyarrow` | PASS | `kernel_only` | `none` |  | 2.665 ms | 3.765 ms | 2.907 ms | 912.24 µs | 2.650 ms–2.703 ms | 9.49 | 393.44 | 167016 |
| low_entropy | `rattle_simd` | PASS | `kernel_only` | `none` | True | 2.598 ms | 3.467 ms | 2.722 ms | 315.20 µs | 2.545 ms–2.637 ms | 9.74 | 403.53 | -1 |
| sorted | `rust_avx512` | PASS | `kernel_only` | `none` |  | 307.50 µs | 323.20 µs | 310.61 µs | 7.20 µs | 306.98 µs–309.91 µs | 82.26 | 3409.95 | 71912 |
| bursty_nulls | `c_clang_avx2` | PASS | `kernel_only` | `none` |  | 1.875 ms | 2.302 ms | 1.903 ms | 203.08 µs | 1.830 ms–1.988 ms | 13.49 | 559.18 | 64416 |
| bursty_nulls | `c_gcc_avx512` | PASS | `kernel_only` | `none` |  | 299.07 µs | 314.57 µs | 302.56 µs | 6.56 µs | 298.37 µs–305.65 µs | 84.58 | 3506.08 | 64512 |
| low_entropy | `c_clang_avx512` | PASS | `kernel_only` | `none` |  | 334.77 µs | 372.24 µs | 337.30 µs | 16.34 µs | 326.51 µs–339.87 µs | 75.57 | 3132.23 | 61080 |
| random_walk | `rattle_scalar` | PASS | `kernel_only` | `none` | True | 4.989 ms | 5.936 ms | 4.918 ms | 984.77 µs | 4.807 ms–5.020 ms | 5.07 | 210.18 | -1 |
| zipfian | `c_gcc_autovec` | PASS | `kernel_only` | `none` |  | 3.326 ms | 3.933 ms | 3.396 ms | 315.17 µs | 3.134 ms–3.536 ms | 7.61 | 315.30 | 62732 |
| sorted | `engine_pyarrow` | PASS | `kernel_only` | `none` |  | 1.620 ms | 1.668 ms | 1.620 ms | 39.02 µs | 1.595 ms–1.635 ms | 15.62 | 647.42 | 163496 |
| random_walk | `engine_numpy` | PASS | `kernel_only` | `none` |  | 3.740 ms | 4.287 ms | 3.773 ms | 429.45 µs | 3.607 ms–4.124 ms | 6.76 | 280.37 | 162536 |
| zipfian | `rust_avx512` | PASS | `kernel_only` | `none` |  | 412.79 µs | 449.15 µs | 415.43 µs | 21.04 µs | 401.56 µs–418.24 µs | 61.28 | 2540.22 | 71896 |
| random_walk | `engine_polars` | PASS | `kernel_only` | `none` |  | 2.304 ms | 4.134 ms | 2.621 ms | 1.143 ms | 1.945 ms–2.711 ms | 10.98 | 455.12 | 163812 |
| splitmix64 | `engine_polars` | PASS | `kernel_only` | `none` |  | 5.328 ms | 6.874 ms | 5.453 ms | 1.138 ms | 4.768 ms–5.784 ms | 4.75 | 196.79 | 172872 |
| low_entropy | `c_clang_avx2` | PASS | `kernel_only` | `none` |  | 1.301 ms | 1.597 ms | 1.363 ms | 208.36 µs | 1.277 ms–1.336 ms | 19.44 | 805.83 | 61044 |
| low_entropy | `cpp_clang` | PASS | `kernel_only` | `none` |  | 1.610 ms | 1.873 ms | 1.620 ms | 142.93 µs | 1.540 ms–1.692 ms | 15.71 | 651.22 | 62812 |
| random_walk | `cpp_clang` | PASS | `kernel_only` | `none` |  | 1.451 ms | 2.043 ms | 1.550 ms | 254.11 µs | 1.442 ms–1.475 ms | 17.43 | 722.60 | 63948 |
| bursty_nulls | `rattle_simd` | PASS | `kernel_only` | `none` | True | 2.639 ms | 3.356 ms | 2.736 ms | 285.09 µs | 2.599 ms–2.718 ms | 9.59 | 397.41 | -1 |
| low_entropy | `c_gcc_avx2` | PASS | `kernel_only` | `none` |  | 1.610 ms | 1.701 ms | 1.617 ms | 42.02 µs | 1.592 ms–1.616 ms | 15.71 | 651.16 | 60984 |
| splitmix64 | `c_clang_autovec` | PASS | `kernel_only` | `none` |  | 4.434 ms | 5.661 ms | 4.618 ms | 483.19 µs | 4.368 ms–4.624 ms | 5.71 | 236.48 | 64668 |
| zipfian | `rust_avx2` | PASS | `kernel_only` | `none` |  | 1.284 ms | 1.308 ms | 1.290 ms | 12.76 µs | 1.281 ms–1.298 ms | 19.70 | 816.59 | 71912 |
| zipfian | `engine_numpy` | PASS | `kernel_only` | `none` |  | 4.814 ms | 5.257 ms | 4.885 ms | 219.47 µs | 4.731 ms–4.918 ms | 5.25 | 217.82 | 163596 |
| sorted | `c_clang_avx512` | PASS | `kernel_only` | `none` |  | 356.06 µs | 384.05 µs | 349.55 µs | 28.68 µs | 330.58 µs–376.60 µs | 71.05 | 2944.90 | 62808 |
| splitmix64 | `c_clang_avx512` | PASS | `kernel_only` | `none` |  | 323.33 µs | 362.85 µs | 334.09 µs | 18.34 µs | 320.70 µs–339.78 µs | 78.24 | 3243.02 | 64624 |
| low_entropy | `rust_avx2` | PASS | `kernel_only` | `none` |  | 1.310 ms | 1.402 ms | 1.329 ms | 63.03 µs | 1.307 ms–1.322 ms | 19.32 | 800.73 | 68644 |
| random_walk | `rust_avx512` | PASS | `kernel_only` | `none` |  | 294.94 µs | 314.51 µs | 299.23 µs | 9.08 µs | 293.61 µs–304.83 µs | 85.77 | 3555.23 | 70876 |
| low_entropy | `engine_numpy` | PASS | `kernel_only` | `none` |  | 8.500 ms | 15.474 ms | 10.100 ms | 3.367 ms | 7.558 ms–10.858 ms | 2.98 | 123.36 | 160312 |
| low_entropy | `rattle_scalar` | PASS | `kernel_only` | `none` | True | 2.534 ms | 3.210 ms | 2.680 ms | 305.32 µs | 2.481 ms–2.705 ms | 9.98 | 413.81 | -1 |
| splitmix64 | `c_clang_avx2` | PASS | `kernel_only` | `none` |  | 1.292 ms | 1.755 ms | 1.358 ms | 177.98 µs | 1.286 ms–1.306 ms | 19.58 | 811.73 | 64564 |
| splitmix64 | `rust_avx512` | PASS | `kernel_only` | `none` |  | 319.17 µs | 357.70 µs | 326.68 µs | 14.96 µs | 318.83 µs–333.29 µs | 79.26 | 3285.34 | 75572 |
| sorted | `rust_avx2` | PASS | `kernel_only` | `none` |  | 1.350 ms | 1.471 ms | 1.367 ms | 55.53 µs | 1.338 ms–1.367 ms | 18.74 | 776.83 | 72044 |
| splitmix64 | `rattle_simd` | PASS | `kernel_only` | `none` | True | 2.562 ms | 2.667 ms | 2.573 ms | 70.91 µs | 2.528 ms–2.590 ms | 9.87 | 409.33 | -1 |
| zipfian | `c_gcc_avx512` | PASS | `kernel_only` | `none` |  | 305.86 µs | 325.98 µs | 305.77 µs | 12.14 µs | 293.86 µs–313.15 µs | 82.71 | 3428.29 | 62752 |
| random_walk | `rust_avx2` | PASS | `kernel_only` | `none` |  | 1.341 ms | 1.378 ms | 1.334 ms | 30.61 µs | 1.303 ms–1.352 ms | 18.86 | 781.77 | 70840 |
| splitmix64 | `c_gcc_avx2` | PASS | `kernel_only` | `none` |  | 1.624 ms | 2.038 ms | 1.699 ms | 166.10 µs | 1.605 ms–1.675 ms | 15.58 | 645.67 | 64580 |
| random_walk | `c_gcc_autovec` | PASS | `kernel_only` | `none` |  | 2.479 ms | 2.546 ms | 2.275 ms | 394.89 µs | 2.437 ms–2.511 ms | 10.20 | 422.95 | 62168 |

## W3_cond_arith

| dataset | impl | status | timing_scope | decompressor | proved | p50 | p95 | mean | std | CI95 | GB/s | Mrows/s | VmHWM KiB |
|---|---|---|---|---|---|---:|---:|---:|---:|---|---:|---:|---:|
| bursty_nulls | `cpp_clang` | PASS | `kernel_only` | `none` |  | 899.38 µs | 1.018 ms | 921.65 µs | 80.76 µs | 888.75 µs–908.98 µs | 28.13 | 1165.89 | 74476 |
| low_entropy | `engine_numpy` | PASS | `kernel_only` | `none` |  | 28.904 ms | 57.889 ms | 33.595 ms | 13.314 ms | 24.384 ms–37.579 ms | 0.88 | 36.28 | 168920 |
| random_walk | `rattle_scalar` | PASS | `kernel_only` | `none` | True | 1.235 ms | 1.321 ms | 1.232 ms | 49.45 µs | 1.195 ms–1.246 ms | 20.49 | 849.12 | -1 |
| sorted | `rust_scalar` | PASS | `kernel_only` | `none` |  | 1.566 ms | 1.992 ms | 1.694 ms | 218.35 µs | 1.468 ms–1.839 ms | 16.15 | 669.61 | 72016 |
| bursty_nulls | `rust_scalar` | PASS | `kernel_only` | `none` |  | 1.409 ms | 1.690 ms | 1.460 ms | 159.49 µs | 1.397 ms–1.434 ms | 17.95 | 744.08 | 75348 |
| sorted | `c_gcc_avx2` | PASS | `kernel_only` | `none` |  | 873.14 µs | 2.156 ms | 1.149 ms | 1.034 ms | 864.70 µs–882.27 µs | 28.97 | 1200.92 | 71068 |
| bursty_nulls | `c_gcc_autovec` | PASS | `kernel_only` | `none` |  | 1.164 ms | 1.206 ms | 1.168 ms | 35.24 µs | 1.155 ms–1.166 ms | 21.74 | 900.98 | 72592 |
| splitmix64 | `c_gcc_avx2` | PASS | `kernel_only` | `none` |  | 885.52 µs | 929.10 µs | 890.53 µs | 25.40 µs | 874.11 µs–891.57 µs | 28.57 | 1184.14 | 72776 |
| zipfian | `engine_polars` | PASS | `kernel_only` | `none` |  | 5.784 ms | 6.364 ms | 5.845 ms | 345.84 µs | 5.591 ms–5.979 ms | 4.37 | 181.28 | 201024 |
| low_entropy | `engine_duckdb` | PASS | `kernel_only` | `none` |  | 59.657 ms | 77.548 ms | 61.956 ms | 8.940 ms | 54.868 ms–64.216 ms | 0.42 | 17.58 | 248840 |
| low_entropy | `rattle_simd` | PASS | `kernel_only` | `none` | True | 4.221 ms | 4.664 ms | 4.219 ms | 373.29 µs | 4.148 ms–4.242 ms | 5.99 | 248.43 | -1 |
| zipfian | `rust_scalar` | PASS | `kernel_only` | `none` |  | 2.311 ms | 2.413 ms | 2.319 ms | 53.08 µs | 2.292 ms–2.330 ms | 10.95 | 453.72 | 71836 |
| zipfian | `c_clang_autovec` | PASS | `kernel_only` | `none` |  | 986.71 µs | 1.257 ms | 1.038 ms | 178.66 µs | 974.82 µs–1.011 ms | 25.64 | 1062.70 | 70920 |
| splitmix64 | `engine_polars` | PASS | `kernel_only` | `none` |  | 3.426 ms | 3.999 ms | 3.423 ms | 354.56 µs | 3.087 ms–3.571 ms | 7.38 | 306.06 | 194804 |
| random_walk | `engine_pyarrow` | PASS | `kernel_only` | `none` |  | 4.866 ms | 5.299 ms | 4.782 ms | 471.98 µs | 4.360 ms–5.216 ms | 5.20 | 215.48 | 189400 |
| random_walk | `c_gcc_avx2` | PASS | `kernel_only` | `none` |  | 871.32 µs | 971.33 µs | 891.82 µs | 50.65 µs | 858.60 µs–921.99 µs | 29.03 | 1203.44 | 70452 |
| zipfian | `rust_avx2` | PASS | `kernel_only` | `none` |  | 888.88 µs | 945.24 µs | 893.86 µs | 33.66 µs | 871.76 µs–915.23 µs | 28.46 | 1179.65 | 71936 |
| low_entropy | `c_gcc_avx2` | PASS | `kernel_only` | `none` |  | 856.52 µs | 908.13 µs | 856.63 µs | 24.85 µs | 836.65 µs–862.08 µs | 29.53 | 1224.22 | 69224 |
| low_entropy | `c_clang_autovec` | PASS | `kernel_only` | `none` |  | 1.302 ms | 1.333 ms | 1.230 ms | 149.75 µs | 1.162 ms–1.316 ms | 19.43 | 805.53 | 69208 |
| splitmix64 | `c_gcc_avx512` | PASS | `kernel_only` | `none` |  | 864.83 µs | 5.028 ms | 1.905 ms | 1.783 ms | 861.37 µs–3.712 ms | 29.25 | 1212.46 | 72796 |
| random_walk | `rust_scalar` | PASS | `kernel_only` | `none` |  | 1.353 ms | 1.752 ms | 1.423 ms | 210.54 µs | 1.341 ms–1.368 ms | 18.70 | 775.00 | 70760 |
| random_walk | `rattle_simd` | PASS | `kernel_only` | `none` | True | 3.031 ms | 3.673 ms | 3.132 ms | 237.26 µs | 3.001 ms–3.143 ms | 8.35 | 345.93 | -1 |
| bursty_nulls | `c_clang_avx2` | PASS | `kernel_only` | `none` |  | 1.317 ms | 1.468 ms | 1.328 ms | 90.13 µs | 1.271 ms–1.366 ms | 19.20 | 796.00 | 72592 |
| zipfian | `rattle_scalar` | PASS | `kernel_only` | `none` | True | 3.765 ms | 4.160 ms | 3.837 ms | 200.54 µs | 3.749 ms–3.800 ms | 6.72 | 278.53 | -1 |
| zipfian | `cpp_clang` | PASS | `kernel_only` | `none` |  | 1.502 ms | 1.684 ms | 1.531 ms | 97.51 µs | 1.481 ms–1.551 ms | 16.84 | 698.07 | 72632 |
| low_entropy | `engine_pyarrow` | PASS | `kernel_only` | `none` |  | 4.448 ms | 6.924 ms | 4.880 ms | 1.201 ms | 4.270 ms–4.741 ms | 5.69 | 235.73 | 180756 |
| bursty_nulls | `rust_avx2` | PASS | `kernel_only` | `none` |  | 896.47 µs | 1.039 ms | 916.21 µs | 70.73 µs | 871.07 µs–962.68 µs | 28.22 | 1169.67 | 75568 |
| random_walk | `rust_avx2` | PASS | `kernel_only` | `none` |  | 869.46 µs | 954.39 µs | 885.61 µs | 33.66 µs | 867.63 µs–879.42 µs | 29.10 | 1206.02 | 70844 |
| random_walk | `engine_polars` | PASS | `kernel_only` | `none` |  | 3.240 ms | 4.097 ms | 3.403 ms | 428.59 µs | 3.177 ms–3.454 ms | 7.81 | 323.62 | 192256 |
| random_walk | `engine_numpy` | PASS | `kernel_only` | `none` |  | 3.296 ms | 3.884 ms | 3.400 ms | 250.98 µs | 3.246 ms–3.420 ms | 7.68 | 318.16 | 162608 |
| random_walk | `c_gcc_avx512` | PASS | `kernel_only` | `none` |  | 880.98 µs | 915.60 µs | 889.71 µs | 13.75 µs | 879.80 µs–896.81 µs | 28.71 | 1190.23 | 70420 |
| sorted | `rust_avx512` | PASS | `kernel_only` | `none` |  | 948.37 µs | 2.176 ms | 1.239 ms | 643.63 µs | 916.67 µs–1.218 ms | 26.67 | 1105.66 | 72012 |
| zipfian | `c_clang_avx512` | PASS | `kernel_only` | `none` |  | 870.65 µs | 1.365 ms | 952.24 µs | 224.04 µs | 859.69 µs–877.79 µs | 29.06 | 1204.36 | 70856 |
| random_walk | `engine_duckdb` | PASS | `kernel_only` | `none` |  | 49.445 ms | 54.912 ms | 49.793 ms | 3.038 ms | 47.704 ms–50.908 ms | 0.51 | 21.21 | 246136 |
| sorted | `c_gcc_autovec` | PASS | `kernel_only` | `none` |  | 1.116 ms | 1.476 ms | 1.185 ms | 159.32 µs | 1.094 ms–1.269 ms | 22.66 | 939.18 | 70980 |
| zipfian | `c_gcc_avx2` | PASS | `kernel_only` | `none` |  | 886.41 µs | 923.18 µs | 892.34 µs | 15.66 µs | 880.27 µs–892.70 µs | 28.54 | 1182.94 | 70808 |
| low_entropy | `rust_scalar` | PASS | `kernel_only` | `none` |  | 1.484 ms | 1.740 ms | 1.515 ms | 153.63 µs | 1.432 ms–1.532 ms | 17.05 | 706.82 | 68556 |
| splitmix64 | `engine_duckdb` | PASS | `kernel_only` | `none` |  | 51.102 ms | 56.391 ms | 51.136 ms | 2.874 ms | 49.248 ms–51.575 ms | 0.50 | 20.52 | 252540 |
| bursty_nulls | `rust_avx512` | PASS | `kernel_only` | `none` |  | 921.54 µs | 1.006 ms | 939.57 µs | 40.94 µs | 912.31 µs–978.08 µs | 27.45 | 1137.85 | 75448 |
| bursty_nulls | `engine_pyarrow` | PASS | `kernel_only` | `none` |  | 8.932 ms | 10.897 ms | 9.264 ms | 1.036 ms | 8.826 ms–9.105 ms | 2.83 | 117.40 | 185080 |
| bursty_nulls | `engine_numpy` | PASS | `kernel_only` | `none` |  | 15.246 ms | 17.151 ms | 15.570 ms | 900.77 µs | 14.869 ms–16.032 ms | 1.66 | 68.78 | 167396 |
| low_entropy | `c_clang_avx512` | PASS | `kernel_only` | `none` |  | 855.98 µs | 876.34 µs | 854.79 µs | 15.01 µs | 837.61 µs–863.15 µs | 29.55 | 1225.00 | 69352 |
| bursty_nulls | `c_clang_avx512` | PASS | `kernel_only` | `none` |  | 922.44 µs | 935.73 µs | 924.63 µs | 6.62 µs | 920.12 µs–929.87 µs | 27.42 | 1136.74 | 72720 |
| zipfian | `engine_pyarrow` | PASS | `kernel_only` | `none` |  | 5.624 ms | 7.648 ms | 6.034 ms | 1.543 ms | 5.545 ms–5.722 ms | 4.50 | 186.46 | 189924 |
| zipfian | `c_clang_avx2` | PASS | `kernel_only` | `none` |  | 902.62 µs | 1.324 ms | 992.34 µs | 342.60 µs | 891.99 µs–932.71 µs | 28.03 | 1161.70 | 70984 |
| low_entropy | `c_gcc_avx512` | PASS | `kernel_only` | `none` |  | 877.14 µs | 917.93 µs | 882.76 µs | 22.36 µs | 872.23 µs–884.45 µs | 28.84 | 1195.45 | 69252 |
| random_walk | `c_gcc_autovec` | PASS | `kernel_only` | `none` |  | 1.151 ms | 1.164 ms | 1.153 ms | 6.78 µs | 1.149 ms–1.159 ms | 21.98 | 911.23 | 70276 |
| low_entropy | `engine_polars` | PASS | `kernel_only` | `none` |  | 2.992 ms | 3.309 ms | 3.063 ms | 151.27 µs | 2.960 ms–3.132 ms | 8.46 | 350.51 | 191376 |
| sorted | `rattle_simd` | PASS | `kernel_only` | `none` | True | 3.101 ms | 3.354 ms | 3.134 ms | 93.20 µs | 3.079 ms–3.123 ms | 8.16 | 338.13 | -1 |
| bursty_nulls | `rattle_simd` | PASS | `kernel_only` | `none` | True | 6.440 ms | 7.501 ms | 6.620 ms | 415.20 µs | 6.429 ms–6.509 ms | 3.93 | 162.82 | -1 |
| sorted | `c_gcc_avx512` | PASS | `kernel_only` | `none` |  | 864.53 µs | 904.30 µs | 870.77 µs | 18.84 µs | 857.59 µs–882.63 µs | 29.26 | 1212.89 | 71012 |
| bursty_nulls | `rattle_scalar` | PASS | `kernel_only` | `none` | True | 4.056 ms | 4.558 ms | 4.101 ms | 301.27 µs | 3.918 ms–4.343 ms | 6.24 | 258.52 | -1 |
| bursty_nulls | `c_gcc_avx512` | PASS | `kernel_only` | `none` |  | 940.69 µs | 1.010 ms | 952.63 µs | 45.16 µs | 911.22 µs–991.46 µs | 26.89 | 1114.69 | 72628 |
| sorted | `rust_avx2` | PASS | `kernel_only` | `none` |  | 856.66 µs | 1.004 ms | 878.95 µs | 62.68 µs | 851.39 µs–877.14 µs | 29.53 | 1224.03 | 71996 |
| splitmix64 | `cpp_clang` | PASS | `kernel_only` | `none` |  | 929.52 µs | 966.09 µs | 920.54 µs | 31.45 µs | 891.10 µs–939.11 µs | 27.22 | 1128.09 | 74520 |
| sorted | `engine_pyarrow` | PASS | `kernel_only` | `none` |  | 3.939 ms | 7.465 ms | 4.690 ms | 1.329 ms | 3.893 ms–4.876 ms | 6.42 | 266.21 | 182472 |
| bursty_nulls | `c_clang_autovec` | PASS | `kernel_only` | `none` |  | 897.99 µs | 1.023 ms | 917.54 µs | 61.77 µs | 890.86 µs–924.83 µs | 28.17 | 1167.69 | 72612 |
| zipfian | `c_gcc_autovec` | PASS | `kernel_only` | `none` |  | 1.172 ms | 1.185 ms | 1.171 ms | 11.46 µs | 1.161 ms–1.178 ms | 21.58 | 894.58 | 70860 |
| sorted | `rattle_scalar` | PASS | `kernel_only` | `none` | True | 1.505 ms | 1.562 ms | 1.420 ms | 161.35 µs | 1.316 ms–1.523 ms | 16.81 | 696.91 | -1 |
| sorted | `cpp_clang` | PASS | `kernel_only` | `none` |  | 1.633 ms | 1.834 ms | 1.660 ms | 104.41 µs | 1.582 ms–1.700 ms | 15.49 | 642.20 | 72788 |
| random_walk | `rust_avx512` | PASS | `kernel_only` | `none` |  | 1.000 ms | 1.110 ms | 1.025 ms | 52.70 µs | 987.43 µs–1.064 ms | 25.29 | 1048.20 | 70884 |
| zipfian | `engine_numpy` | PASS | `kernel_only` | `none` |  | 12.639 ms | 13.339 ms | 12.740 ms | 363.04 µs | 12.518 ms–12.860 ms | 2.00 | 82.96 | 163820 |
| bursty_nulls | `engine_duckdb` | PASS | `kernel_only` | `none` |  | 56.580 ms | 64.079 ms | 57.849 ms | 4.014 ms | 56.033 ms–60.467 ms | 0.45 | 18.53 | 250892 |
| random_walk | `c_clang_avx512` | PASS | `kernel_only` | `none` |  | 848.96 µs | 862.92 µs | 851.34 µs | 6.85 µs | 846.13 µs–856.94 µs | 29.80 | 1235.13 | 70376 |
| splitmix64 | `rust_avx512` | PASS | `kernel_only` | `none` |  | 1.034 ms | 1.741 ms | 1.166 ms | 536.58 µs | 980.94 µs–1.045 ms | 24.46 | 1013.99 | 75504 |
| zipfian | `c_gcc_avx512` | PASS | `kernel_only` | `none` |  | 923.85 µs | 2.168 ms | 1.186 ms | 1.031 ms | 888.73 µs–958.75 µs | 27.38 | 1135.01 | 70924 |
| splitmix64 | `c_clang_autovec` | PASS | `kernel_only` | `none` |  | 916.71 µs | 936.06 µs | 917.98 µs | 11.71 µs | 910.31 µs–921.30 µs | 27.60 | 1143.84 | 72760 |
| splitmix64 | `c_gcc_autovec` | PASS | `kernel_only` | `none` |  | 1.890 ms | 2.716 ms | 2.009 ms | 411.33 µs | 1.831 ms–1.925 ms | 13.38 | 554.66 | 72784 |
| sorted | `c_clang_avx512` | PASS | `kernel_only` | `none` |  | 880.22 µs | 902.83 µs | 880.99 µs | 12.69 µs | 869.60 µs–889.82 µs | 28.74 | 1191.27 | 70968 |
| low_entropy | `c_gcc_autovec` | PASS | `kernel_only` | `none` |  | 2.066 ms | 2.092 ms | 2.001 ms | 191.15 µs | 2.064 ms–2.071 ms | 12.24 | 507.44 | 69204 |
| sorted | `engine_numpy` | PASS | `kernel_only` | `none` |  | 10.667 ms | 15.340 ms | 10.493 ms | 2.839 ms | 7.580 ms–12.247 ms | 2.37 | 98.30 | 164544 |
| low_entropy | `cpp_clang` | PASS | `kernel_only` | `none` |  | 903.53 µs | 1.277 ms | 959.10 µs | 138.31 µs | 887.59 µs–913.17 µs | 28.00 | 1160.53 | 71068 |
| splitmix64 | `rust_avx2` | PASS | `kernel_only` | `none` |  | 838.60 µs | 873.80 µs | 845.49 µs | 14.91 µs | 836.18 µs–847.12 µs | 30.17 | 1250.38 | 75580 |
| low_entropy | `c_clang_avx2` | PASS | `kernel_only` | `none` |  | 997.61 µs | 2.025 ms | 1.202 ms | 575.58 µs | 889.43 µs–1.089 ms | 25.36 | 1051.09 | 69220 |
| low_entropy | `rattle_scalar` | PASS | `kernel_only` | `none` | True | 1.456 ms | 1.521 ms | 1.440 ms | 74.70 µs | 1.425 ms–1.484 ms | 17.37 | 720.10 | -1 |
| splitmix64 | `engine_numpy` | PASS | `kernel_only` | `none` |  | 21.469 ms | 24.020 ms | 21.991 ms | 1.411 ms | 20.730 ms–22.919 ms | 1.18 | 48.84 | 167520 |
| low_entropy | `rust_avx2` | PASS | `kernel_only` | `none` |  | 1.152 ms | 1.763 ms | 1.190 ms | 387.39 µs | 990.01 µs–1.251 ms | 21.95 | 909.91 | 68488 |
| random_walk | `c_clang_autovec` | PASS | `kernel_only` | `none` |  | 877.73 µs | 913.46 µs | 883.36 µs | 15.05 µs | 871.32 µs–888.80 µs | 28.82 | 1194.65 | 70352 |
| splitmix64 | `engine_pyarrow` | PASS | `kernel_only` | `none` |  | 8.730 ms | 9.427 ms | 8.793 ms | 330.86 µs | 8.527 ms–8.844 ms | 2.90 | 120.11 | 184156 |
| splitmix64 | `rust_scalar` | PASS | `kernel_only` | `none` |  | 1.562 ms | 2.373 ms | 1.703 ms | 365.11 µs | 1.453 ms–1.724 ms | 16.19 | 671.21 | 75616 |
| splitmix64 | `c_clang_avx512` | PASS | `kernel_only` | `none` |  | 890.77 µs | 914.53 µs | 890.01 µs | 13.75 µs | 882.12 µs–895.01 µs | 28.40 | 1177.15 | 72836 |
| splitmix64 | `rattle_simd` | PASS | `kernel_only` | `none` | True | 8.231 ms | 10.042 ms | 8.462 ms | 1.009 ms | 7.855 ms–8.516 ms | 3.07 | 127.39 | -1 |
| sorted | `c_clang_avx2` | PASS | `kernel_only` | `none` |  | 889.00 µs | 940.80 µs | 891.04 µs | 34.77 µs | 863.00 µs–911.89 µs | 28.46 | 1179.51 | 71036 |
| bursty_nulls | `c_gcc_avx2` | PASS | `kernel_only` | `none` |  | 1.022 ms | 1.368 ms | 1.078 ms | 188.33 µs | 895.07 µs–1.223 ms | 24.76 | 1026.43 | 72688 |
| random_walk | `c_clang_avx2` | PASS | `kernel_only` | `none` |  | 1.163 ms | 1.212 ms | 1.161 ms | 46.52 µs | 1.156 ms–1.185 ms | 21.74 | 901.31 | 70384 |
| zipfian | `rattle_simd` | PASS | `kernel_only` | `none` | True | 5.022 ms | 5.797 ms | 5.185 ms | 374.27 µs | 4.915 ms–5.184 ms | 5.04 | 208.79 | -1 |
| zipfian | `engine_duckdb` | PASS | `kernel_only` | `none` |  | 63.304 ms | 67.391 ms | 63.197 ms | 2.881 ms | 60.693 ms–63.755 ms | 0.40 | 16.56 | 249032 |
| random_walk | `cpp_clang` | PASS | `kernel_only` | `none` |  | 970.09 µs | 1.011 ms | 973.43 µs | 25.85 µs | 952.34 µs–991.98 µs | 26.08 | 1080.91 | 72204 |
| splitmix64 | `c_clang_avx2` | PASS | `kernel_only` | `none` |  | 867.37 µs | 1.113 ms | 907.70 µs | 93.96 µs | 865.14 µs–884.55 µs | 29.17 | 1208.91 | 72868 |
| bursty_nulls | `engine_polars` | PASS | `kernel_only` | `none` |  | 3.012 ms | 3.964 ms | 3.241 ms | 370.61 µs | 3.005 ms–3.358 ms | 8.40 | 348.12 | 194420 |
| sorted | `engine_polars` | PASS | `kernel_only` | `none` |  | 3.314 ms | 3.650 ms | 3.353 ms | 160.06 µs | 3.278 ms–3.340 ms | 7.63 | 316.42 | 192632 |
| low_entropy | `rust_avx512` | PASS | `kernel_only` | `none` |  | 985.55 µs | 1.028 ms | 993.13 µs | 19.82 µs | 979.27 µs–1.001 ms | 25.67 | 1063.95 | 68568 |
| zipfian | `rust_avx512` | PASS | `kernel_only` | `none` |  | 976.35 µs | 1.175 ms | 1.012 ms | 111.15 µs | 968.99 µs–988.29 µs | 25.91 | 1073.97 | 71964 |
| sorted | `engine_duckdb` | PASS | `kernel_only` | `none` |  | 52.007 ms | 61.716 ms | 53.154 ms | 4.268 ms | 49.917 ms–55.472 ms | 0.49 | 20.16 | 250204 |
| splitmix64 | `rattle_scalar` | PASS | `kernel_only` | `none` | True | 6.648 ms | 9.635 ms | 7.230 ms | 1.175 ms | 6.458 ms–7.479 ms | 3.81 | 157.73 | -1 |
| sorted | `c_clang_autovec` | PASS | `kernel_only` | `none` |  | 1.314 ms | 1.350 ms | 1.259 ms | 132.47 µs | 1.200 ms–1.336 ms | 19.25 | 797.89 | 70956 |

## Methodology

- Execution order of `(workload × dataset × implementation × decompressor)` cells is shuffled with a seeded RNG to avoid thermal/cache drift bias.
- **timing_scope=`kernel_only`**: C/C++/Rust pre-allocate output + scratch outside the loop; engines construct Arrow/Polars/DuckDB inputs (and `duckdb.connect()`) once before warmup; Rattle loads the dataset once and runs a persistent GO/ACK kernel loop (no spawn, no full data pipe per trial). Result byte-packing / hashing is after the timer.
- W6 never uses opaque `auto`: every row records an explicit `decompressor` (`libdeflate` / `zlib-ng` / `zlib` / `rattle_zip`).
- W5 engine rows that cannot unpack 10-bit natively are `SKIPPED` (`no_native_10bit_unpack`) — they never silently alias NumPy.
- Rattle rows are always emitted. Unverified or absent binaries are `SKIPPED` (never dropped). A proved row records `proved: true` and `binary_sha256` matching `proof_manifest.json`.
- Rattle proofs are **Level-3 memory-safety & termination**, not functional equivalence to the oracle.
- Statistics: median (p50), p95, mean, sample std, 95% bootstrap CI on the median.
- Throughput uses p50 vs logical input bytes `n*24 + ceil(n/8)` and row count.
- Peak RSS from `/proc/self/status` `VmHWM` (and `ru_maxrss` when the binary reports it).
- `perf stat` cycles/instructions/IPC/branch-misses/LLC misses when permitted; otherwise skipped.
- Bit-for-bit SHA-256 of the canonical result blob against the locked Python oracle. Mismatch → `PARITY_FAIL`.
- Engines pinned to one thread (`OMP_NUM_THREADS=1`, `OPENBLAS_NUM_THREADS=1`, `POLARS_MAX_THREADS=1`, `ARROW_NUM_THREADS=1`, DuckDB `threads=1`).

