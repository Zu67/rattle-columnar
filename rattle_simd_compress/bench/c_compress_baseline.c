#define _GNU_SOURCE
#include <immintrin.h>
#include <stdint.h>
#include <stddef.h>

/* Deterministic PCG64 (XSL-RR) non-periodic signed integer generators in [-500000, 500000). */
static inline uint64_t pcg64_next(uint64_t *s_hi, uint64_t *s_lo) {
    unsigned __int128 st = ((unsigned __int128)(*s_hi) << 64) | (unsigned __int128)(*s_lo);
    unsigned __int128 mul = ((unsigned __int128)2549297995355413924ULL << 64) | 4865540595714422341ULL;
    st = st * mul + 1442695040888963407ULL;
    *s_hi = (uint64_t)(st >> 64);
    *s_lo = (uint64_t)st;
    uint64_t x = (uint64_t)(st >> 64) ^ (uint64_t)st;
    unsigned r = (unsigned)(st >> 122);
    return (x >> r) | (x << ((-r) & 63));
}

void gen_pcg64_i64(int64_t *out, size_t n, uint64_t seed) {
    uint64_t s_hi = seed ^ 0x9e3779b97f4a7c15ULL;
    uint64_t s_lo = seed * 0xbf58476d1ce4e5b9ULL + 1ULL;
    for (size_t i = 0; i < n; i++) {
        uint64_t u = pcg64_next(&s_hi, &s_lo);
        out[i] = (int64_t)(u % 1000000ULL) - 500000LL;
    }
}

void gen_pcg64_i32(int32_t *out, size_t n, uint64_t seed) {
    uint64_t s_hi = seed ^ 0x9e3779b97f4a7c15ULL;
    uint64_t s_lo = seed * 0xbf58476d1ce4e5b9ULL + 1ULL;
    for (size_t i = 0; i < n; i++) {
        uint64_t u = pcg64_next(&s_hi, &s_lo);
        out[i] = (int32_t)(u % 1000000ULL) - 500000;
    }
}

/* 1. Scalar i64 filter (compiled with -fno-tree-vectorize for true scalar baseline). */
size_t c_scalar_filter_i64(
    const int64_t *restrict a,
    int64_t thresh,
    int64_t *restrict out,
    size_t n
) {
    size_t w = 0;
    for (size_t i = 0; i < n; i++) {
        int64_t ai = a[i];
        if (ai > thresh) {
            out[w++] = ai;
        }
    }
    return w;
}

/* 2. Hand-tuned C AVX-512 8-lane i64 filter: _mm512_cmpgt_epi64_mask + _mm512_mask_compressstoreu_epi64. */
size_t c_avx512_vpcompressq_i64(
    const int64_t *restrict a,
    int64_t thresh,
    int64_t *restrict out,
    size_t n
) {
    const __m512i vt = _mm512_set1_epi64(thresh);
    size_t w = 0;
    size_t i = 0;
    for (; i + 8 <= n; i += 8) {
        __m512i va = _mm512_loadu_si512((const void *)(a + i));
        __mmask8 m = _mm512_cmpgt_epi64_mask(va, vt);
        if (m) {
            _mm512_mask_compressstoreu_epi64(out + w, m, va);
            w += (size_t)__builtin_popcount((unsigned)m);
        }
    }
    for (; i < n; i++) {
        int64_t ai = a[i];
        if (ai > thresh) {
            out[w++] = ai;
        }
    }
    return w;
}

/* 3. Scalar i32 filter (compiled with -fno-tree-vectorize for true scalar baseline). */
size_t c_scalar_filter_i32(
    const int32_t *restrict a,
    int32_t thresh,
    int32_t *restrict out,
    size_t n
) {
    size_t w = 0;
    for (size_t i = 0; i < n; i++) {
        int32_t ai = a[i];
        if (ai > thresh) {
            out[w++] = ai;
        }
    }
    return w;
}

/* 4. Hand-tuned C AVX-512 8-lane i32 filter (YMM, exact 8-lane match to rattle_simd_compress::v_compress_i32). */
size_t c_avx512_vpcompressd_8_i32(
    const int32_t *restrict a,
    int32_t thresh,
    int32_t *restrict out,
    size_t n
) {
    const __m256i vt = _mm256_set1_epi32(thresh);
    size_t w = 0;
    size_t i = 0;
    for (; i + 8 <= n; i += 8) {
        __m256i va = _mm256_loadu_si256((const __m256i *)(a + i));
        __mmask8 m = _mm256_cmpgt_epi32_mask(va, vt);
        if (m) {
            _mm256_mask_compressstoreu_epi32(out + w, m, va);
            w += (size_t)__builtin_popcount((unsigned)m);
        }
    }
    for (; i < n; i++) {
        int32_t ai = a[i];
        if (ai > thresh) {
            out[w++] = ai;
        }
    }
    return w;
}

/* 5. Hand-tuned C AVX-512 16-lane i32 filter (ZMM reference, 2x wider than K=8 tile). */
size_t c_avx512_vpcompressd_16_i32(
    const int32_t *restrict a,
    int32_t thresh,
    int32_t *restrict out,
    size_t n
) {
    const __m512i vt = _mm512_set1_epi32(thresh);
    size_t w = 0;
    size_t i = 0;
    for (; i + 16 <= n; i += 16) {
        __m512i va = _mm512_loadu_si512((const void *)(a + i));
        __mmask16 m = _mm512_cmpgt_epi32_mask(va, vt);
        if (m) {
            _mm512_mask_compressstoreu_epi32(out + w, m, va);
            w += (size_t)__builtin_popcount((unsigned)m);
        }
    }
    for (; i < n; i++) {
        int32_t ai = a[i];
        if (ai > thresh) {
            out[w++] = ai;
        }
    }
    return w;
}
