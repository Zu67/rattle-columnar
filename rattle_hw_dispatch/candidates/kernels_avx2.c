/* AVX2 4×i64 kernel.
 * Compile: -O3 -fPIC -fno-lto -mavx2 -mno-avx512f -mno-avx512vl -mno-avx512bw
 *          -mno-avx512dq -mno-avx512vbmi2
 *
 * File-level flags (not target attributes) so GCC/Clang cannot emit EVEX
 * even when the rest of the .so was built with AVX-512 TUs.
 */
#include "kernels_common.h"
#include <immintrin.h>

KernelResult hw_avx2(const int64_t *restrict a, const int64_t *restrict b,
                     const int64_t *restrict c, const uint8_t *restrict bv,
                     int64_t *restrict out, size_t n) {
    const __m256i v100 = _mm256_set1_epi64x(HW_PRED_A_GT);
    const __m256i v500 = _mm256_set1_epi64x(HW_PRED_C_LT);
    size_t w = 0;
    uint64_t acc = 0;
    size_t i = 0;
    for (; i + 8 <= n; i += 8) {
        __m256i a0 = _mm256_loadu_si256((const __m256i *)(a + i));
        __m256i c0 = _mm256_loadu_si256((const __m256i *)(c + i));
        __m256i m0 = _mm256_and_si256(_mm256_cmpgt_epi64(a0, v100),
                                     _mm256_cmpgt_epi64(v500, c0));
        unsigned lo = (unsigned)_mm256_movemask_pd(_mm256_castsi256_pd(m0));

        __m256i a1 = _mm256_loadu_si256((const __m256i *)(a + i + 4));
        __m256i c1 = _mm256_loadu_si256((const __m256i *)(c + i + 4));
        __m256i m1 = _mm256_and_si256(_mm256_cmpgt_epi64(a1, v100),
                                     _mm256_cmpgt_epi64(v500, c1));
        unsigned hi = (unsigned)_mm256_movemask_pd(_mm256_castsi256_pd(m1));

        unsigned mask = (lo | (hi << 4)) & (unsigned)bv[i >> 3];
        while (mask) {
            unsigned bit = (unsigned)__builtin_ctz(mask);
            int64_t proj = wrap_proj(a[i + bit], b[i + bit]);
            out[w++] = proj;
            acc += (uint64_t)proj;
            mask &= mask - 1u;
        }
    }
    return scalar_tail(a, b, c, bv, out, n, i, w, acc);
}
