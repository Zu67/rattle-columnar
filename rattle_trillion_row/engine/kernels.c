#include "kernels.h"
#include <immintrin.h>
#include <time.h>

static inline uint64_t nsec_now(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (uint64_t)ts.tv_sec * 1000000000ULL + (uint64_t)ts.tv_nsec;
}

int detect_isa(void) {
#if defined(__AVX512F__)
    return ISA_AVX512;
#elif defined(__AVX2__)
    return ISA_AVX2;
#else
    return ISA_SCALAR;
#endif
}

const char *isa_name(int isa) {
    switch (isa) {
    case ISA_SCALAR: return "scalar";
    case ISA_AVX2: return "avx2";
    case ISA_AVX512: return "avx512";
    default: return "auto";
    }
}

static inline int bit_at(const uint8_t *bv, size_t i) {
    return (bv[i >> 3] >> (i & 7)) & 1;
}

void gen_tile_ab(int64_t *a, int64_t *b, int64_t *c, uint8_t *bv, uint64_t row0, size_t n) {
    memset(bv, 0, (n + 7) / 8);
    for (size_t i = 0; i < n; i++) {
        uint64_t row = row0 + (uint64_t)i;
        a[i] = (int64_t)lane_u64(row, 0);
        b[i] = (int64_t)lane_u64(row, 1);
        c[i] = (int64_t)lane_u64(row, 2);
        if ((lane_u64(row, 3) & 7ULL) != 0) bv[i >> 3] |= (uint8_t)(1u << (i & 7));
    }
}

void gen_tile_c(int64_t *a, int64_t *b, int32_t *c32, uint8_t *bv, uint64_t row0, size_t n) {
    memset(bv, 0, (n + 7) / 8);
    for (size_t i = 0; i < n; i++) {
        uint64_t row = row0 + (uint64_t)i;
        a[i] = (int64_t)lane_u64(row, 0);
        b[i] = (int64_t)lane_u64(row, 1);
        c32[i] = to_i32(lane_u64(row, 2));
        if ((lane_u64(row, 3) & 7ULL) != 0) bv[i >> 3] |= (uint8_t)(1u << (i & 7));
    }
}

static void kernel_ab_scalar(const int64_t *a, const int64_t *b, const int64_t *c,
                             const uint8_t *bv, uint64_t logical0, size_t n, Acc *acc) {
    acc_see_range(acc, logical0, logical0 + (uint64_t)n);
    for (size_t i = 0; i < n; i++) {
        uint64_t idx = logical0 + (uint64_t)i;
        if (row_matches_ab(a[i], c[i], bit_at(bv, i)))
            acc_surviving(acc, idx, wrap_proj(a[i], b[i]));
    }
}

#if defined(__AVX2__)
static void kernel_ab_avx2(const int64_t *a, const int64_t *b, const int64_t *c,
                           const uint8_t *bv, uint64_t logical0, size_t n, Acc *acc) {
    const __m256i v100 = _mm256_set1_epi64x(PRED_A);
    const __m256i v500 = _mm256_set1_epi64x(PRED_C);
    size_t i = 0;
    for (; i + 8 <= n; i += 8) {
        __m256i a0 = _mm256_loadu_si256((const __m256i *)(a + i));
        __m256i c0 = _mm256_loadu_si256((const __m256i *)(c + i));
        __m256i m0 = _mm256_and_si256(_mm256_cmpgt_epi64(a0, v100), _mm256_cmpgt_epi64(v500, c0));
        unsigned lo = (unsigned)_mm256_movemask_pd(_mm256_castsi256_pd(m0));
        __m256i a1 = _mm256_loadu_si256((const __m256i *)(a + i + 4));
        __m256i c1 = _mm256_loadu_si256((const __m256i *)(c + i + 4));
        __m256i m1 = _mm256_and_si256(_mm256_cmpgt_epi64(a1, v100), _mm256_cmpgt_epi64(v500, c1));
        unsigned hi = (unsigned)_mm256_movemask_pd(_mm256_castsi256_pd(m1));
        unsigned mask = (lo | (hi << 4)) & (unsigned)bv[i >> 3];
        acc_see_range(acc, logical0 + (uint64_t)i, logical0 + (uint64_t)i + 8);
        while (mask) {
            unsigned bit = (unsigned)__builtin_ctz(mask);
            uint64_t idx = logical0 + (uint64_t)(i + bit);
            acc_surviving(acc, idx, wrap_proj(a[i + bit], b[i + bit]));
            mask &= mask - 1;
        }
    }
    if (i < n) kernel_ab_scalar(a + i, b + i, c + i, bv + (i >> 3), logical0 + (uint64_t)i, n - i, acc);
}
#endif

#if defined(__AVX512F__)
static void kernel_ab_avx512(const int64_t *a, const int64_t *b, const int64_t *c,
                             const uint8_t *bv, uint64_t logical0, size_t n, Acc *acc) {
    const __m512i v100 = _mm512_set1_epi64(PRED_A);
    const __m512i v500 = _mm512_set1_epi64(PRED_C);
    size_t i = 0;
    for (; i + 8 <= n; i += 8) {
        __m512i va = _mm512_loadu_si512((const void *)(a + i));
        __m512i vc = _mm512_loadu_si512((const void *)(c + i));
        __mmask8 m = _mm512_cmpgt_epi64_mask(va, v100)
                   & _mm512_cmplt_epi64_mask(vc, v500)
                   & (__mmask8)bv[i >> 3];
        unsigned mm = (unsigned)m;
        acc_see_range(acc, logical0 + (uint64_t)i, logical0 + (uint64_t)i + 8);
        while (mm) {
            unsigned bit = (unsigned)__builtin_ctz(mm);
            uint64_t idx = logical0 + (uint64_t)(i + bit);
            acc_surviving(acc, idx, wrap_proj(a[i + bit], b[i + bit]));
            mm &= mm - 1;
        }
    }
    if (i < n) kernel_ab_scalar(a + i, b + i, c + i, bv + (i >> 3), logical0 + (uint64_t)i, n - i, acc);
}
#endif

void kernel_ab(const int64_t *a, const int64_t *b, const int64_t *c, const uint8_t *bv,
               uint64_t logical0, size_t n, int isa, Acc *acc) {
    if (isa == ISA_AUTO) isa = detect_isa();
#if defined(__AVX512F__)
    if (isa == ISA_AVX512) {
        kernel_ab_avx512(a, b, c, bv, logical0, n, acc);
        return;
    }
#endif
#if defined(__AVX2__)
    if (isa == ISA_AVX2) {
        kernel_ab_avx2(a, b, c, bv, logical0, n, acc);
        return;
    }
#endif
    kernel_ab_scalar(a, b, c, bv, logical0, n, acc);
}

static void kernel_c_scalar(const int64_t *a, const int64_t *b, const int32_t *c32,
                            const uint8_t *bv, uint64_t logical0, size_t n, uint32_t sel, Acc *acc) {
    acc_see_range(acc, logical0, logical0 + (uint64_t)n);
    for (size_t i = 0; i < n; i++) {
        uint64_t idx = logical0 + (uint64_t)i;
        if (row_matches_c(a[i], bit_at(bv, i), sel))
            acc_surviving(acc, idx, row_proj_c(a[i], b[i], c32[i]));
    }
}

void kernel_c(const int64_t *a, const int64_t *b, const int32_t *c32, const uint8_t *bv,
              uint64_t logical0, size_t n, uint32_t sel, int isa, Acc *acc) {
    (void)isa;
    kernel_c_scalar(a, b, c32, bv, logical0, n, sel, acc);
}

enum { TILE = 65536 };

void stream_ab(uint64_t start, uint64_t end, int isa, Acc *acc, uint64_t *kernel_ns, uint64_t *gen_ns) {
    size_t cap = TILE;
    int64_t *a = (int64_t *)xaligned(cap * 8);
    int64_t *b = (int64_t *)xaligned(cap * 8);
    int64_t *c = (int64_t *)xaligned(cap * 8);
    uint8_t *bv = (uint8_t *)xaligned((cap + 7) / 8 + 8);
    uint64_t tgen = 0, tk = 0;
    uint64_t i = start;
    while (i < end) {
        size_t n = (end - i) > cap ? cap : (size_t)(end - i);
        uint64_t t0 = nsec_now();
        gen_tile_ab(a, b, c, bv, i, n);
        uint64_t t1 = nsec_now();
        kernel_ab(a, b, c, bv, i, n, isa, acc);
        uint64_t t2 = nsec_now();
        tgen += t1 - t0;
        tk += t2 - t1;
        i += (uint64_t)n;
    }
    if (kernel_ns) *kernel_ns += tk;
    if (gen_ns) *gen_ns += tgen;
    free(a); free(b); free(c); free(bv);
}

void stream_c(uint64_t start, uint64_t end, uint32_t sel, int isa, Acc *acc, uint64_t *kernel_ns, uint64_t *gen_ns) {
    size_t cap = TILE;
    int64_t *a = (int64_t *)xaligned(cap * 8);
    int64_t *b = (int64_t *)xaligned(cap * 8);
    int32_t *c32 = (int32_t *)xaligned(cap * 4);
    uint8_t *bv = (uint8_t *)xaligned((cap + 7) / 8 + 8);
    uint64_t tgen = 0, tk = 0;
    uint64_t i = start;
    while (i < end) {
        size_t n = (end - i) > cap ? cap : (size_t)(end - i);
        uint64_t t0 = nsec_now();
        gen_tile_c(a, b, c32, bv, i, n);
        uint64_t t1 = nsec_now();
        kernel_c(a, b, c32, bv, i, n, sel, isa, acc);
        uint64_t t2 = nsec_now();
        tgen += t1 - t0;
        tk += t2 - t1;
        i += (uint64_t)n;
    }
    if (kernel_ns) *kernel_ns += tk;
    if (gen_ns) *gen_ns += tgen;
    free(a); free(b); free(c32); free(bv);
}

void repeated_ab(const int64_t *a, const int64_t *b, const int64_t *c, const uint8_t *bv,
                 size_t tile_n, uint64_t log_start, uint64_t log_end, int isa, Acc *acc) {
    /* Values at logical i come from unique row (i % tile_n). Bitmap is the full tile. */
    uint64_t i = log_start;
    while (i < log_end) {
        size_t j = (size_t)(i % (uint64_t)tile_n);
        size_t n = (size_t)(log_end - i);
        if (n > tile_n - j) n = tile_n - j;
        if ((j & 7) == 0) {
            kernel_ab(a + j, b + j, c + j, bv + (j >> 3), i, n, isa, acc);
        } else {
            acc_see_range(acc, i, i + (uint64_t)n);
            for (size_t k = 0; k < n; k++) {
                uint64_t idx = i + (uint64_t)k;
                size_t row = j + k;
                if (row_matches_ab(a[row], c[row], bit_at(bv, row)))
                    acc_surviving(acc, idx, wrap_proj(a[row], b[row]));
            }
        }
        i += (uint64_t)n;
    }
}
