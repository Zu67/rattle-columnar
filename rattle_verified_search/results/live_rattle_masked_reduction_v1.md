# Track 4 search report — `masked_reduction_v1`

- mode: `rattle`
- provenance: `RATTLE_VERDICT`
- simulated: `False`
- winner: `branchless_select`
- native baseline compiler: `gcc` `-O3 -march=native -std=c11` (`gcc (Debian 14.2.0-19) 14.2.0`)

| candidate | accepted | theorem_ok | verdict_ok | oracle_parity_ok | verification_scope | binary_sha256 |
|---|---|---|---|---|---|---|
| `scalar_baseline` | True | True | True | True | `rattle_source` | `c282b40db9ccb3f5f0750024bf2143acefaf85303ac1f78a269eb53d9258ee9d` |
| `unrolled_4x` | True | True | True | True | `rattle_source` | `0b728cd1a70a307552cf8759b5d7584335604ef47788e9c37fccc9a34a91971a` |
| `branchless_select` | True | True | True | True | `rattle_source` | `02faaa378e3f044b54d25a7dfc77965ae6c2956b75f61fe6a749cdc49c965fac` |
| `shift_add_strength_reduced` | True | True | True | True | `rattle_source` | `01e455163f995e6afe11d06bcd986e1b06d48b1d16f6c4b43ef58dd76254be36` |
| `tiled_l2_small` | True | True | True | True | `rattle_source` | `15e9e1c2c50d2e479c4a062db2be4af34a0a81363805091da35ea2a763012ccd` |
| `tiled_l2_large` | True | True | True | True | `rattle_source` | `474072587d7004235495a9144e2d7eb90c01f56c0bd8755e9122b6ac1c584861` |
| `fused_streaming` | True | True | True | True | `rattle_source` | `e5bbbbe276697b05425844c8d2efbaa2e773a9ea30c3fea59b28e0eac6f58497` |
| `unfused_materialized` | True | True | True | True | `rattle_source` | `305fd680350b20021f0fb00e27042f5f725c1e3686f6658980e35068b1338315` |
| `unrolled_4x_branchless_v3` | True | True | True | True | `rattle_source` | `c45ef58236e2347d9130f202b2711544390de2e645813f7c1f33995d913a7014` |
| `simd_avx512` | True | True | True | True | `rattle_source` | `2ef8a071378e79a309ab3554b7967a2db4e57446f8cc333badd342757fe7355d` |
| `ai_scalar_ok` | True | True | True | True | `rattle_source` | `089348a01d56bced20db57cd672443a2fe95e6254a6b551268cbd4b5d8625c6a` |
| `neg_wrong_predicate` | False | False | False | False | `rattle_source` | `` |
| `neg_off_by_one` | False | False | False | False | `rattle_source` | `` |
| `neg_broken_null_or_overflow` | False | False | False | False | `rattle_source` | `` |

## Bench (includes native GCC/Clang `-O3 -march=native` baseline)

| candidate | n | p50_ns | ms | GB/s | compiler | flags | provenance |
|---|---|---|---|---|---|---|---|
| `unrolled_4x` | 8192 | 5236 | 0.005 | 26.991 | `` | `` | `RATTLE_VERDICT` |
| `ai_scalar_ok` | 8192 | 5195 | 0.005 | 27.200 | `` | `` | `RATTLE_VERDICT` |
| `shift_add_strength_reduced` | 8192 | 5398 | 0.005 | 26.178 | `` | `` | `RATTLE_VERDICT` |
| `simd_avx512` | 8192 | 12691 | 0.013 | 11.135 | `` | `` | `RATTLE_VERDICT` |
| `unrolled_4x_branchless_v3` | 8192 | 5344 | 0.005 | 26.445 | `` | `` | `RATTLE_VERDICT` |
| `tiled_l2_small` | 8192 | 5202 | 0.005 | 27.163 | `` | `` | `RATTLE_VERDICT` |
| `unfused_materialized` | 8192 | 6448 | 0.006 | 21.915 | `` | `` | `RATTLE_VERDICT` |
| `scalar_baseline` | 8192 | 5390 | 0.005 | 26.216 | `` | `` | `RATTLE_VERDICT` |
| `fused_streaming` | 8192 | 5510 | 0.006 | 25.645 | `` | `` | `RATTLE_VERDICT` |
| `branchless_select` | 8192 | 5145 | 0.005 | 27.465 | `` | `` | `RATTLE_VERDICT` |
| `tiled_l2_large` | 8192 | 6043 | 0.006 | 23.384 | `` | `` | `RATTLE_VERDICT` |
| `native_c_o3_march_native` | 8192 | 28734 | 0.029 | 4.918 | `gcc` | `-O3 -march=native -std=c11` | `NATIVE_C_O3_MARCH_NATIVE` |
| `native_gcc_o3_scalar_baseline` | 8192 | 30772 | 0.031 | 4.592 | `gcc` | `-O3 -march=native -std=c11` | `NATIVE_C_O3_MARCH_NATIVE` |
| `native_clang_o3_fused_streaming` | 8192 | 8385 | 0.008 | 16.853 | `clang` | `-O3 -march=native -std=c11` | `NATIVE_C_O3_MARCH_NATIVE` |
| `native_clang_o3_scalar_baseline` | 8192 | 8221 | 0.008 | 17.190 | `clang` | `-O3 -march=native -std=c11` | `NATIVE_C_O3_MARCH_NATIVE` |
| `native_clang_o3_unrolled_4x_branchless_v3` | 8192 | 12759 | 0.013 | 11.075 | `clang` | `-O3 -march=native -std=c11` | `NATIVE_C_O3_MARCH_NATIVE` |
| `unrolled_4x` | 8192 | 2824 | 0.003 | 50.037 | `` | `` | `RATTLE_VERDICT` |
| `ai_scalar_ok` | 8192 | 4136 | 0.004 | 34.166 | `` | `` | `RATTLE_VERDICT` |
| `shift_add_strength_reduced` | 8192 | 2169 | 0.002 | 65.149 | `` | `` | `RATTLE_VERDICT` |
| `simd_avx512` | 8192 | 22180 | 0.022 | 6.371 | `` | `` | `RATTLE_VERDICT` |
| `unrolled_4x_branchless_v3` | 8192 | 5360 | 0.005 | 26.363 | `` | `` | `RATTLE_VERDICT` |
| `tiled_l2_small` | 8192 | 4426 | 0.004 | 31.925 | `` | `` | `RATTLE_VERDICT` |
| `unfused_materialized` | 8192 | 3907 | 0.004 | 36.165 | `` | `` | `RATTLE_VERDICT` |
| `scalar_baseline` | 8192 | 2172 | 0.002 | 65.054 | `` | `` | `RATTLE_VERDICT` |
| `fused_streaming` | 8192 | 2061 | 0.002 | 68.551 | `` | `` | `RATTLE_VERDICT` |
| `branchless_select` | 8192 | 2095 | 0.002 | 67.465 | `` | `` | `RATTLE_VERDICT` |
| `tiled_l2_large` | 8192 | 2415 | 0.002 | 58.511 | `` | `` | `RATTLE_VERDICT` |
| `native_c_o3_march_native` | 8192 | 12813 | 0.013 | 11.029 | `gcc` | `-O3 -march=native -std=c11` | `NATIVE_C_O3_MARCH_NATIVE` |
| `native_gcc_o3_scalar_baseline` | 8192 | 8067 | 0.008 | 17.517 | `gcc` | `-O3 -march=native -std=c11` | `NATIVE_C_O3_MARCH_NATIVE` |
| `native_clang_o3_fused_streaming` | 8192 | 8189 | 0.008 | 17.257 | `clang` | `-O3 -march=native -std=c11` | `NATIVE_C_O3_MARCH_NATIVE` |
| `native_clang_o3_scalar_baseline` | 8192 | 11001 | 0.011 | 12.845 | `clang` | `-O3 -march=native -std=c11` | `NATIVE_C_O3_MARCH_NATIVE` |
| `native_clang_o3_unrolled_4x_branchless_v3` | 8192 | 12579 | 0.013 | 11.234 | `clang` | `-O3 -march=native -std=c11` | `NATIVE_C_O3_MARCH_NATIVE` |
| `unrolled_4x` | 16384 | 62355 | 0.062 | 4.533 | `` | `` | `RATTLE_VERDICT` |
| `ai_scalar_ok` | 16384 | 31269 | 0.031 | 9.039 | `` | `` | `RATTLE_VERDICT` |
| `shift_add_strength_reduced` | 16384 | 38766 | 0.039 | 7.290 | `` | `` | `RATTLE_VERDICT` |
| `simd_avx512` | 16384 | 43090 | 0.043 | 6.559 | `` | `` | `RATTLE_VERDICT` |
| `unrolled_4x_branchless_v3` | 16384 | 21836 | 0.022 | 12.943 | `` | `` | `RATTLE_VERDICT` |
| `tiled_l2_small` | 16384 | 43097 | 0.043 | 6.558 | `` | `` | `RATTLE_VERDICT` |
| `unfused_materialized` | 16384 | 35393 | 0.035 | 7.985 | `` | `` | `RATTLE_VERDICT` |
| `scalar_baseline` | 16384 | 15914 | 0.016 | 17.759 | `` | `` | `RATTLE_VERDICT` |
| `fused_streaming` | 16384 | 22123 | 0.022 | 12.775 | `` | `` | `RATTLE_VERDICT` |
| `branchless_select` | 16384 | 15503 | 0.016 | 18.230 | `` | `` | `RATTLE_VERDICT` |
| `tiled_l2_large` | 16384 | 40803 | 0.041 | 6.927 | `` | `` | `RATTLE_VERDICT` |
| `native_c_o3_march_native` | 16384 | 56287 | 0.056 | 5.021 | `gcc` | `-O3 -march=native -std=c11` | `NATIVE_C_O3_MARCH_NATIVE` |
| `native_gcc_o3_scalar_baseline` | 16384 | 58148 | 0.058 | 4.860 | `gcc` | `-O3 -march=native -std=c11` | `NATIVE_C_O3_MARCH_NATIVE` |
| `native_clang_o3_fused_streaming` | 16384 | 17328 | 0.017 | 16.310 | `clang` | `-O3 -march=native -std=c11` | `NATIVE_C_O3_MARCH_NATIVE` |
| `native_clang_o3_scalar_baseline` | 16384 | 32496 | 0.032 | 8.697 | `clang` | `-O3 -march=native -std=c11` | `NATIVE_C_O3_MARCH_NATIVE` |
| `native_clang_o3_unrolled_4x_branchless_v3` | 16384 | 25657 | 0.026 | 11.015 | `clang` | `-O3 -march=native -std=c11` | `NATIVE_C_O3_MARCH_NATIVE` |
| `unrolled_4x` | 1000000 | 3730753 | 3.731 | 4.624 | `` | `` | `RATTLE_VERDICT` |
| `ai_scalar_ok` | 1000000 | 3617569 | 3.618 | 4.768 | `` | `` | `RATTLE_VERDICT` |
| `shift_add_strength_reduced` | 1000000 | 3601683 | 3.602 | 4.789 | `` | `` | `RATTLE_VERDICT` |
| `simd_avx512` | 1000000 | 5172815 | 5.173 | 3.335 | `` | `` | `RATTLE_VERDICT` |
| `unrolled_4x_branchless_v3` | 1000000 | 3672650 | 3.673 | 4.697 | `` | `` | `RATTLE_VERDICT` |
| `tiled_l2_small` | 1000000 | 3736363 | 3.736 | 4.617 | `` | `` | `RATTLE_VERDICT` |
| `unfused_materialized` | 1000000 | 3667855 | 3.668 | 4.703 | `` | `` | `RATTLE_VERDICT` |
| `scalar_baseline` | 1000000 | 3691852 | 3.692 | 4.672 | `` | `` | `RATTLE_VERDICT` |
| `fused_streaming` | 1000000 | 3745538 | 3.746 | 4.605 | `` | `` | `RATTLE_VERDICT` |
| `branchless_select` | 1000000 | 4024517 | 4.025 | 4.286 | `` | `` | `RATTLE_VERDICT` |
| `tiled_l2_large` | 1000000 | 3848153 | 3.848 | 4.483 | `` | `` | `RATTLE_VERDICT` |
| `native_c_o3_march_native` | 1000000 | 6538308 | 6.538 | 2.638 | `gcc` | `-O3 -march=native -std=c11` | `NATIVE_C_O3_MARCH_NATIVE` |
| `native_gcc_o3_scalar_baseline` | 1000000 | 6567291 | 6.567 | 2.627 | `gcc` | `-O3 -march=native -std=c11` | `NATIVE_C_O3_MARCH_NATIVE` |
| `native_clang_o3_fused_streaming` | 1000000 | 5625421 | 5.625 | 3.066 | `clang` | `-O3 -march=native -std=c11` | `NATIVE_C_O3_MARCH_NATIVE` |
| `native_clang_o3_scalar_baseline` | 1000000 | 5706367 | 5.706 | 3.023 | `clang` | `-O3 -march=native -std=c11` | `NATIVE_C_O3_MARCH_NATIVE` |
| `native_clang_o3_unrolled_4x_branchless_v3` | 1000000 | 1759815 | 1.760 | 9.802 | `clang` | `-O3 -march=native -std=c11` | `NATIVE_C_O3_MARCH_NATIVE` |

## Disclosure / Caveats

- **`simd_avx512` is a scalar-fallback, non-consuming wrapper.** The 8-lane chunk invokes `rattle_simd_lib::v_mul_i64_checked`, which is itself implemented with eight scalar `overflowing_mul`s. Each lane product `prods[k]` is passed to `step_reduce_prod`, which binds it (`let _simd_prod = prod;` and `let _simd_mul_ovf = mul_o;`) and discards it; `step_reduce_row` returns the scalar result that becomes the new `(acc, ovf)`. The SIMD lane products are therefore **not** accumulated. Direct accumulation of the SIMD product did not discharge `rattle theorem`'s tactic, so the verified candidate keeps the scalar fallback. The candidate passes `rattle theorem` + `rattle verdict -O3` + op=1 oracle parity, but it is not a SIMD-product-consuming AVX-512 reduction. The chunk call is also guarded by an `if i % 8 == 0` branch (8 scalar steps otherwise) so the locked `loop-i` needs no alignment conjunct.
- **1M-row comparison (honest):** at `n=1_000_000`, the Clang `-O3 -march=native` `native_clang_o3_unrolled_4x_branchless_v3` baseline (1,759.815 µs p50) beats the best verified Rattle candidate, `shift_add_strength_reduced` (3,601.683 µs p50), by about 2.0x. Best verified Rattle candidates beat the other Clang and GCC `-O3 -march=native` baselines at this size. Timings use the in-process `op=2` loop.
- The numeric values in this report and in `live_rattle_search.json` are unchanged from the live run.
