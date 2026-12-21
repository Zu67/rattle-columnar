# Track 4 search report — `filtered_affine_v1`

- mode: `rattle`
- provenance: `RATTLE_VERDICT`
- simulated: `False`
- winner: `unrolled_4x`
- native baseline compiler: `gcc` `-O3 -march=native -std=c11` (`gcc (Debian 14.2.0-19) 14.2.0`)

| candidate | accepted | theorem_ok | verdict_ok | oracle_parity_ok | verification_scope | binary_sha256 |
|---|---|---|---|---|---|---|
| `scalar_baseline` | True | True | True | True | `rattle_source` | `25a626df1fe5cb52161f16c5851782899742974c2ab66c1038a672670f74a240` |
| `unrolled_4x` | True | True | True | True | `rattle_source` | `cc67b0f13c731505bfcfa9d0d69f61c5e311058d7b430f3c7ad44646823d7847` |
| `branchless_select` | True | True | True | True | `rattle_source` | `bfcbd9bcad40f44812a6ee98d5e9d9321582a719d28646a6f19df858772baa73` |
| `shift_add_strength_reduced` | True | True | True | True | `rattle_source` | `a2bc38ae2a827e7ca0468b448a95d005512e988de8812efce573ea7271b4b695` |
| `tiled_l2_small` | True | True | True | True | `rattle_source` | `a062d7ba6080fff8dad5be2e22053f237518dd6758b556c3cc59e318642df510` |
| `tiled_l2_large` | True | True | True | True | `rattle_source` | `b4ad8bc36e79efc479705f485c8f033b71c4ca7cb084770974126ca5a3cfae3f` |
| `fused_streaming` | True | True | True | True | `rattle_source` | `7ca98366a351418e9275019196196739b49ecf7939cedffba987863e3817d9dd` |
| `unfused_materialized` | True | True | True | True | `rattle_source` | `8fdf5ab9bfa2a03a6eb4ac35b8a7ce59ffee1e1ea8ae5b3eb1a0d106b09c4c21` |
| `unrolled_4x_branchless_v3` | True | True | True | True | `rattle_source` | `9a419b6882584d30ebb68341079a5bf6a4b57c3bd50f8f7d369a22179ffbdd28` |
| `simd_avx512` | True | True | True | True | `rattle_source` | `50e004a8a85a898a93dfa41a12770090b8610507a855789fe3f361406814538d` |
| `ai_fused_strength_reduced` | True | True | True | True | `rattle_source` | `324648ae5fe62375e6f16050f09f34901aec8544d4a9a08ea069fa46dde6a5b6` |
| `neg_wrong_predicate` | False | False | False | False | `rattle_source` | `` |
| `neg_off_by_one` | False | False | False | False | `rattle_source` | `` |
| `neg_broken_null_or_overflow` | False | False | False | False | `rattle_source` | `` |
| `ai_buggy_ge_predicate` | False | False | False | False | `rattle_source` | `` |

## Bench (includes native GCC/Clang `-O3 -march=native` baseline)

| candidate | n | p50_ns | ms | GB/s | compiler | flags | provenance |
|---|---|---|---|---|---|---|---|
| `unrolled_4x` | 8192 | 8590 | 0.009 | 23.008 | `` | `` | `RATTLE_VERDICT` |
| `ai_fused_strength_reduced` | 8192 | 9926 | 0.010 | 19.911 | `` | `` | `RATTLE_VERDICT` |
| `shift_add_strength_reduced` | 8192 | 10225 | 0.010 | 19.328 | `` | `` | `RATTLE_VERDICT` |
| `simd_avx512` | 8192 | 15609 | 0.016 | 12.661 | `` | `` | `RATTLE_VERDICT` |
| `unrolled_4x_branchless_v3` | 8192 | 12118 | 0.012 | 16.309 | `` | `` | `RATTLE_VERDICT` |
| `tiled_l2_small` | 8192 | 9812 | 0.010 | 20.143 | `` | `` | `RATTLE_VERDICT` |
| `unfused_materialized` | 8192 | 17866 | 0.018 | 11.062 | `` | `` | `RATTLE_VERDICT` |
| `scalar_baseline` | 8192 | 8634 | 0.009 | 22.889 | `` | `` | `RATTLE_VERDICT` |
| `fused_streaming` | 8192 | 9804 | 0.010 | 20.159 | `` | `` | `RATTLE_VERDICT` |
| `branchless_select` | 8192 | 21390 | 0.021 | 9.240 | `` | `` | `RATTLE_VERDICT` |
| `tiled_l2_large` | 8192 | 18363 | 0.018 | 10.762 | `` | `` | `RATTLE_VERDICT` |
| `native_c_o3_march_native` | 8192 | 10608 | 0.011 | 18.630 | `gcc` | `-O3 -march=native -std=c11` | `NATIVE_C_O3_MARCH_NATIVE` |
| `native_gcc_o3_scalar_baseline` | 8192 | 11146 | 0.011 | 17.731 | `gcc` | `-O3 -march=native -std=c11` | `NATIVE_C_O3_MARCH_NATIVE` |
| `native_clang_o3_fused_streaming` | 8192 | 9533 | 0.010 | 20.731 | `clang` | `-O3 -march=native -std=c11` | `NATIVE_C_O3_MARCH_NATIVE` |
| `native_clang_o3_scalar_baseline` | 8192 | 36568 | 0.037 | 5.404 | `clang` | `-O3 -march=native -std=c11` | `NATIVE_C_O3_MARCH_NATIVE` |
| `native_clang_o3_unrolled_4x_branchless_v3` | 8192 | 11831 | 0.012 | 16.704 | `clang` | `-O3 -march=native -std=c11` | `NATIVE_C_O3_MARCH_NATIVE` |
| `unrolled_4x` | 8192 | 7225 | 0.007 | 27.356 | `` | `` | `RATTLE_VERDICT` |
| `ai_fused_strength_reduced` | 8192 | 9300 | 0.009 | 21.251 | `` | `` | `RATTLE_VERDICT` |
| `shift_add_strength_reduced` | 8192 | 10071 | 0.010 | 19.625 | `` | `` | `RATTLE_VERDICT` |
| `simd_avx512` | 8192 | 11886 | 0.012 | 16.627 | `` | `` | `RATTLE_VERDICT` |
| `unrolled_4x_branchless_v3` | 8192 | 12934 | 0.013 | 15.280 | `` | `` | `RATTLE_VERDICT` |
| `tiled_l2_small` | 8192 | 8678 | 0.009 | 22.775 | `` | `` | `RATTLE_VERDICT` |
| `unfused_materialized` | 8192 | 15236 | 0.015 | 12.971 | `` | `` | `RATTLE_VERDICT` |
| `scalar_baseline` | 8192 | 8570 | 0.009 | 23.060 | `` | `` | `RATTLE_VERDICT` |
| `fused_streaming` | 8192 | 10224 | 0.010 | 19.330 | `` | `` | `RATTLE_VERDICT` |
| `branchless_select` | 8192 | 11769 | 0.012 | 16.793 | `` | `` | `RATTLE_VERDICT` |
| `tiled_l2_large` | 8192 | 7305 | 0.007 | 27.055 | `` | `` | `RATTLE_VERDICT` |
| `native_c_o3_march_native` | 8192 | 24454 | 0.024 | 8.082 | `gcc` | `-O3 -march=native -std=c11` | `NATIVE_C_O3_MARCH_NATIVE` |
| `native_gcc_o3_scalar_baseline` | 8192 | 7289 | 0.007 | 27.113 | `gcc` | `-O3 -march=native -std=c11` | `NATIVE_C_O3_MARCH_NATIVE` |
| `native_clang_o3_fused_streaming` | 8192 | 6942 | 0.007 | 28.468 | `clang` | `-O3 -march=native -std=c11` | `NATIVE_C_O3_MARCH_NATIVE` |
| `native_clang_o3_scalar_baseline` | 8192 | 6946 | 0.007 | 28.454 | `clang` | `-O3 -march=native -std=c11` | `NATIVE_C_O3_MARCH_NATIVE` |
| `native_clang_o3_unrolled_4x_branchless_v3` | 8192 | 11029 | 0.011 | 17.919 | `clang` | `-O3 -march=native -std=c11` | `NATIVE_C_O3_MARCH_NATIVE` |
| `unrolled_4x` | 16384 | 37153 | 0.037 | 10.639 | `` | `` | `RATTLE_VERDICT` |
| `ai_fused_strength_reduced` | 16384 | 38106 | 0.038 | 10.373 | `` | `` | `RATTLE_VERDICT` |
| `shift_add_strength_reduced` | 16384 | 21928 | 0.022 | 18.026 | `` | `` | `RATTLE_VERDICT` |
| `simd_avx512` | 16384 | 44888 | 0.045 | 8.805 | `` | `` | `RATTLE_VERDICT` |
| `unrolled_4x_branchless_v3` | 16384 | 28617 | 0.029 | 13.812 | `` | `` | `RATTLE_VERDICT` |
| `tiled_l2_small` | 16384 | 31615 | 0.032 | 12.502 | `` | `` | `RATTLE_VERDICT` |
| `unfused_materialized` | 16384 | 58530 | 0.059 | 6.753 | `` | `` | `RATTLE_VERDICT` |
| `scalar_baseline` | 16384 | 24232 | 0.024 | 16.311 | `` | `` | `RATTLE_VERDICT` |
| `fused_streaming` | 16384 | 31251 | 0.031 | 12.648 | `` | `` | `RATTLE_VERDICT` |
| `branchless_select` | 16384 | 27525 | 0.028 | 14.360 | `` | `` | `RATTLE_VERDICT` |
| `tiled_l2_large` | 16384 | 23408 | 0.023 | 16.886 | `` | `` | `RATTLE_VERDICT` |
| `native_c_o3_march_native` | 16384 | 32960 | 0.033 | 11.992 | `gcc` | `-O3 -march=native -std=c11` | `NATIVE_C_O3_MARCH_NATIVE` |
| `native_gcc_o3_scalar_baseline` | 16384 | 29547 | 0.030 | 13.378 | `gcc` | `-O3 -march=native -std=c11` | `NATIVE_C_O3_MARCH_NATIVE` |
| `native_clang_o3_fused_streaming` | 16384 | 20001 | 0.020 | 19.762 | `clang` | `-O3 -march=native -std=c11` | `NATIVE_C_O3_MARCH_NATIVE` |
| `native_clang_o3_scalar_baseline` | 16384 | 19929 | 0.020 | 19.833 | `clang` | `-O3 -march=native -std=c11` | `NATIVE_C_O3_MARCH_NATIVE` |
| `native_clang_o3_unrolled_4x_branchless_v3` | 16384 | 21031 | 0.021 | 18.795 | `clang` | `-O3 -march=native -std=c11` | `NATIVE_C_O3_MARCH_NATIVE` |
| `unrolled_4x` | 1000000 | 7387468 | 7.387 | 3.266 | `` | `` | `RATTLE_VERDICT` |
| `ai_fused_strength_reduced` | 1000000 | 7097855 | 7.098 | 3.399 | `` | `` | `RATTLE_VERDICT` |
| `shift_add_strength_reduced` | 1000000 | 6962512 | 6.963 | 3.465 | `` | `` | `RATTLE_VERDICT` |
| `simd_avx512` | 1000000 | 6773191 | 6.773 | 3.562 | `` | `` | `RATTLE_VERDICT` |
| `unrolled_4x_branchless_v3` | 1000000 | 7519778 | 7.520 | 3.208 | `` | `` | `RATTLE_VERDICT` |
| `tiled_l2_small` | 1000000 | 6751771 | 6.752 | 3.573 | `` | `` | `RATTLE_VERDICT` |
| `unfused_materialized` | 1000000 | 9083055 | 9.083 | 2.656 | `` | `` | `RATTLE_VERDICT` |
| `scalar_baseline` | 1000000 | 6879074 | 6.879 | 3.507 | `` | `` | `RATTLE_VERDICT` |
| `fused_streaming` | 1000000 | 8115545 | 8.116 | 2.973 | `` | `` | `RATTLE_VERDICT` |
| `branchless_select` | 1000000 | 9427748 | 9.428 | 2.559 | `` | `` | `RATTLE_VERDICT` |
| `tiled_l2_large` | 1000000 | 8412107 | 8.412 | 2.868 | `` | `` | `RATTLE_VERDICT` |
| `native_c_o3_march_native` | 1000000 | 8117645 | 8.118 | 2.972 | `gcc` | `-O3 -march=native -std=c11` | `NATIVE_C_O3_MARCH_NATIVE` |
| `native_gcc_o3_scalar_baseline` | 1000000 | 7905865 | 7.906 | 3.052 | `gcc` | `-O3 -march=native -std=c11` | `NATIVE_C_O3_MARCH_NATIVE` |
| `native_clang_o3_fused_streaming` | 1000000 | 6502513 | 6.503 | 3.710 | `clang` | `-O3 -march=native -std=c11` | `NATIVE_C_O3_MARCH_NATIVE` |
| `native_clang_o3_scalar_baseline` | 1000000 | 7178299 | 7.178 | 3.361 | `clang` | `-O3 -march=native -std=c11` | `NATIVE_C_O3_MARCH_NATIVE` |
| `native_clang_o3_unrolled_4x_branchless_v3` | 1000000 | 1435010 | 1.435 | 16.812 | `clang` | `-O3 -march=native -std=c11` | `NATIVE_C_O3_MARCH_NATIVE` |

## Disclosure / Caveats

- **1M-row comparison (honest):** at `n=1_000_000`, the Clang `-O3 -march=native` `native_clang_o3_unrolled_4x_branchless_v3` baseline (1,435.009 µs p50) beats the best verified Rattle candidate, `tiled_l2_small` (6,751.771 µs p50), by about 4.7x. Best verified Rattle candidates beat the GCC `-O3 -march=native` baselines at this size (GCC fused 8,117.645 µs, GCC scalar 7,905.865 µs). Timings use the in-process `op=2` loop.
- The numeric values in this report and in `live_rattle_search.json` are unchanged from the live run.
