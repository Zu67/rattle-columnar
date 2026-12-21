/* AVX-512F-only inner loop. Included by the avx512f / vl_bw_dq / vbmi2 TUs.
 *
 * Intrinsics used here are AVX-512F: loadu, cmpgt/cmplt_epi64_mask,
 * mask_mov, mask_compressstoreu, add/slli, set1, setzero, reduce_add.
 * Mask combination is done in GPRs so -mavx512f -mno-avx512bw -mno-avx512dq
 * emits kmovw rather than kmovb (DQ) / kmovd/kmovq (BW).
 */
#ifndef RATTLE_HW_DISPATCH_KERNELS_AVX512_CORE_H
#define RATTLE_HW_DISPATCH_KERNELS_AVX512_CORE_H

#include "kernels_common.h"
#include <immintrin.h>

static KernelResult hw_avx512_core(
    const int64_t *restrict a, const int64_t *restrict b,
    const int64_t *restrict c, const uint8_t *restrict bv,
    int64_t *restrict out, size_t n
) {
    const __m512i v100 = _mm512_set1_epi64(HW_PRED_A_GT);
    const __m512i v500 = _mm512_set1_epi64(HW_PRED_C_LT);
    size_t w = 0;
    uint64_t acc = 0;
    size_t i = 0;
    for (; i + 8 <= n; i += 8) {
        __m512i va = _mm512_loadu_si512((const void *)(a + i));
        __m512i vc = _mm512_loadu_si512((const void *)(c + i));
        unsigned m = (unsigned)_mm512_cmpgt_epi64_mask(va, v100)
                   & (unsigned)_mm512_cmplt_epi64_mask(vc, v500)
                   & (unsigned)bv[i >> 3];
        m &= 0xffu;
        if (m) {
            __m512i vb = _mm512_loadu_si512((const void *)(b + i));
            __m512i v3a = _mm512_add_epi64(_mm512_slli_epi64(va, 1), va);
            __m512i vres = _mm512_add_epi64(v3a, vb);
            __mmask8 km = (__mmask8)m;
            _mm512_mask_compressstoreu_epi64(out + w, km, vres);
            w += (size_t)__builtin_popcount(m);
            __m512i z = _mm512_setzero_si512();
            __m512i sel = _mm512_mask_mov_epi64(z, km, vres);
            acc += (uint64_t)_mm512_reduce_add_epi64(sel);
        }
    }
    return scalar_tail(a, b, c, bv, out, n, i, w, acc);
}

#endif /* RATTLE_HW_DISPATCH_KERNELS_AVX512_CORE_H */
