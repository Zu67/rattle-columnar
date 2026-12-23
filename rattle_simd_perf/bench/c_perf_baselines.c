/*
 * Fastest equivalent branchless C AVX-512 filter-compress baselines
 * Compiled with: gcc -O3 -march=native -shared -fPIC
 */
#include <immintrin.h>
#include <stddef.h>
#include <stdint.h>

size_t c_avx512_branchless_i64(const int64_t *restrict a, int64_t thresh, int64_t *restrict out, size_t n) {
    const __m512i vth = _mm512_set1_epi64(thresh);
    size_t i = 0, w = 0;
    for (; i + 8 <= n; i += 8) {
        __m512i v = _mm512_loadu_si512((const void *)(a + i));
        __mmask8 m = _mm512_cmpgt_epi64_mask(v, vth);
        _mm512_mask_compressstoreu_epi64(out + w, m, v);
        w += (size_t)__builtin_popcount((unsigned)m);
    }
    for (; i < n; i++) {
        int64_t x = a[i];
        out[w] = x;
        w += (size_t)(x > thresh);
    }
    return w;
}

size_t c_avx512_branchless_unroll2_i64(const int64_t *restrict a, int64_t thresh, int64_t *restrict out, size_t n) {
    const __m512i vth = _mm512_set1_epi64(thresh);
    size_t i = 0, w = 0;
    for (; i + 16 <= n; i += 16) {
        __m512i v0 = _mm512_loadu_si512((const void *)(a + i));
        __m512i v1 = _mm512_loadu_si512((const void *)(a + i + 8));
        __mmask8 m0 = _mm512_cmpgt_epi64_mask(v0, vth);
        __mmask8 m1 = _mm512_cmpgt_epi64_mask(v1, vth);
        _mm512_mask_compressstoreu_epi64(out + w, m0, v0);
        w += (size_t)__builtin_popcount((unsigned)m0);
        _mm512_mask_compressstoreu_epi64(out + w, m1, v1);
        w += (size_t)__builtin_popcount((unsigned)m1);
    }
    for (; i + 8 <= n; i += 8) {
        __m512i v = _mm512_loadu_si512((const void *)(a + i));
        __mmask8 m = _mm512_cmpgt_epi64_mask(v, vth);
        _mm512_mask_compressstoreu_epi64(out + w, m, v);
        w += (size_t)__builtin_popcount((unsigned)m);
    }
    for (; i < n; i++) {
        int64_t x = a[i];
        out[w] = x;
        w += (size_t)(x > thresh);
    }
    return w;
}

size_t c_avx512_branchless_unroll4_i64(const int64_t *restrict a, int64_t thresh, int64_t *restrict out, size_t n) {
    const __m512i vth = _mm512_set1_epi64(thresh);
    size_t i = 0, w = 0;
    for (; i + 32 <= n; i += 32) {
        __m512i v0 = _mm512_loadu_si512((const void *)(a + i));
        __m512i v1 = _mm512_loadu_si512((const void *)(a + i + 8));
        __m512i v2 = _mm512_loadu_si512((const void *)(a + i + 16));
        __m512i v3 = _mm512_loadu_si512((const void *)(a + i + 24));
        __mmask8 m0 = _mm512_cmpgt_epi64_mask(v0, vth);
        __mmask8 m1 = _mm512_cmpgt_epi64_mask(v1, vth);
        __mmask8 m2 = _mm512_cmpgt_epi64_mask(v2, vth);
        __mmask8 m3 = _mm512_cmpgt_epi64_mask(v3, vth);
        _mm512_mask_compressstoreu_epi64(out + w, m0, v0);
        w += (size_t)__builtin_popcount((unsigned)m0);
        _mm512_mask_compressstoreu_epi64(out + w, m1, v1);
        w += (size_t)__builtin_popcount((unsigned)m1);
        _mm512_mask_compressstoreu_epi64(out + w, m2, v2);
        w += (size_t)__builtin_popcount((unsigned)m2);
        _mm512_mask_compressstoreu_epi64(out + w, m3, v3);
        w += (size_t)__builtin_popcount((unsigned)m3);
    }
    for (; i + 8 <= n; i += 8) {
        __m512i v = _mm512_loadu_si512((const void *)(a + i));
        __mmask8 m = _mm512_cmpgt_epi64_mask(v, vth);
        _mm512_mask_compressstoreu_epi64(out + w, m, v);
        w += (size_t)__builtin_popcount((unsigned)m);
    }
    for (; i < n; i++) {
        int64_t x = a[i];
        out[w] = x;
        w += (size_t)(x > thresh);
    }
    return w;
}

size_t c_avx512_branchless_i32_8(const int32_t *restrict a, int32_t thresh, int32_t *restrict out, size_t n) {
    const __m256i vth = _mm256_set1_epi32(thresh);
    size_t i = 0, w = 0;
    for (; i + 8 <= n; i += 8) {
        __m256i v = _mm256_loadu_si256((const void *)(a + i));
        __mmask8 m = _mm256_cmpgt_epi32_mask(v, vth);
        _mm256_mask_compressstoreu_epi32(out + w, m, v);
        w += (size_t)__builtin_popcount((unsigned)m);
    }
    for (; i < n; i++) {
        int32_t x = a[i];
        out[w] = x;
        w += (size_t)(x > thresh);
    }
    return w;
}

size_t c_avx512_branchless_i32_16(const int32_t *restrict a, int32_t thresh, int32_t *restrict out, size_t n) {
    const __m512i vth = _mm512_set1_epi32(thresh);
    size_t i = 0, w = 0;
    for (; i + 16 <= n; i += 16) {
        __m512i v = _mm512_loadu_si512((const void *)(a + i));
        __mmask16 m = _mm512_cmpgt_epi32_mask(v, vth);
        _mm512_mask_compressstoreu_epi32(out + w, m, v);
        w += (size_t)__builtin_popcount((unsigned)m);
    }
    for (; i < n; i++) {
        int32_t x = a[i];
        out[w] = x;
        w += (size_t)(x > thresh);
    }
    return w;
}

size_t c_avx512_branchless_unroll2_i32_16(const int32_t *restrict a, int32_t thresh, int32_t *restrict out, size_t n) {
    const __m512i vth = _mm512_set1_epi32(thresh);
    size_t i = 0, w = 0;
    for (; i + 32 <= n; i += 32) {
        __m512i v0 = _mm512_loadu_si512((const void *)(a + i));
        __m512i v1 = _mm512_loadu_si512((const void *)(a + i + 16));
        __mmask16 m0 = _mm512_cmpgt_epi32_mask(v0, vth);
        __mmask16 m1 = _mm512_cmpgt_epi32_mask(v1, vth);
        _mm512_mask_compressstoreu_epi32(out + w, m0, v0);
        w += (size_t)__builtin_popcount((unsigned)m0);
        _mm512_mask_compressstoreu_epi32(out + w, m1, v1);
        w += (size_t)__builtin_popcount((unsigned)m1);
    }
    for (; i + 16 <= n; i += 16) {
        __m512i v = _mm512_loadu_si512((const void *)(a + i));
        __mmask16 m = _mm512_cmpgt_epi32_mask(v, vth);
        _mm512_mask_compressstoreu_epi32(out + w, m, v);
        w += (size_t)__builtin_popcount((unsigned)m);
    }
    for (; i < n; i++) {
        int32_t x = a[i];
        out[w] = x;
        w += (size_t)(x > thresh);
    }
    return w;
}
