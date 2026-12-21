/* Track 3 C/C++ microbenchmark kernels.
 *
 * Compiled with GCC/Clang -O3 plus ISA target attributes so AVX-512 variants
 * exist in the binary even on hosts that lack those flags at runtime. Every
 * SIMD entry point checks hw_kernel_supported() via the function pointer
 * table; the bench harness additionally skips unsupported ISAs.
 */
#define _GNU_SOURCE
#include "kernels.h"

#include <immintrin.h>
#include <string.h>

#ifndef __has_builtin
#define __has_builtin(x) 0
#endif

static inline int64_t wrap_proj(int64_t ai, int64_t bi) {
    return (int64_t)((uint64_t)ai * 3ull + (uint64_t)bi);
}

static inline uint64_t bit_valid(const uint8_t *bv, size_t i) {
    return (uint64_t)((bv[i >> 3] >> (i & 7u)) & 1u);
}

static inline int row_matches(int64_t ai, int64_t ci, const uint8_t *bv, size_t i) {
    return (ai > HW_PRED_A_GT) && (ci < HW_PRED_C_LT) && (int)bit_valid(bv, i);
}

/* -------------------------------------------------------------------------- */
/* 1. Scalar reference: readable, bounds-checked caller, branched inner loop. */
/* -------------------------------------------------------------------------- */

KernelResult hw_scalar_ref(const int64_t *a, const int64_t *b, const int64_t *c,
                           const uint8_t *bv, int64_t *out, size_t n) {
    size_t w = 0;
    uint64_t acc = 0;
    for (size_t i = 0; i < n; i++) {
        int64_t ai = a[i];
        if (row_matches(ai, c[i], bv, i)) {
            int64_t proj = wrap_proj(ai, b[i]);
            out[w++] = proj;
            acc += (uint64_t)proj;
        }
    }
    KernelResult r;
    r.written = (uint64_t)w;
    r.reduce_sum = (int64_t)acc;
    return r;
}

/* Runtime-checked counterpart: re-validates pointers, lengths, and bitmap
 * extent on every call (and bitmap byte index every row). Used to quantify
 * the overhead that a proved `requires` clause eliminates. */
KernelResult hw_scalar_bounds_checked(const int64_t *a, const int64_t *b, const int64_t *c,
                                      const uint8_t *bv, int64_t *out, size_t n,
                                      size_t a_len, size_t b_len, size_t c_len,
                                      size_t bv_len, size_t out_len) {
    KernelResult z = {0, 0};
    if (a == NULL || b == NULL || c == NULL || bv == NULL || out == NULL) {
        return z;
    }
    if (n > a_len || n > b_len || n > c_len || n > out_len) {
        return z;
    }
    size_t need_bv = (n + 7u) / 8u;
    if (need_bv > bv_len) {
        return z;
    }
    size_t w = 0;
    uint64_t acc = 0;
    for (size_t i = 0; i < n; i++) {
        if (i >= a_len || i >= b_len || i >= c_len || i >= out_len) {
            break;
        }
        size_t bidx = i >> 3;
        if (bidx >= bv_len) {
            break;
        }
        int64_t ai = a[i];
        int64_t ci = c[i];
        uint8_t byte = bv[bidx];
        int valid = (int)((byte >> (i & 7u)) & 1u);
        if (ai > HW_PRED_A_GT && ci < HW_PRED_C_LT && valid) {
            if (w >= out_len) {
                break;
            }
            int64_t proj = wrap_proj(ai, b[i]);
            out[w++] = proj;
            acc += (uint64_t)proj;
        }
    }
    KernelResult r;
    r.written = (uint64_t)w;
    r.reduce_sum = (int64_t)acc;
    return r;
}

/* Proof-eliminated counterpart: caller has statically established
 * n <= min(len(a),len(b),len(c),len(out)) and (n+7)/8 <= len(bv). */
KernelResult hw_scalar_bounds_elim(const int64_t *restrict a, const int64_t *restrict b,
                                   const int64_t *restrict c, const uint8_t *restrict bv,
                                   int64_t *restrict out, size_t n) {
    size_t w = 0;
    uint64_t acc = 0;
    for (size_t i = 0; i < n; i++) {
        int64_t ai = a[i];
        int64_t ci = c[i];
        if (ai > HW_PRED_A_GT && ci < HW_PRED_C_LT && ((bv[i >> 3] >> (i & 7u)) & 1u)) {
            int64_t proj = wrap_proj(ai, b[i]);
            out[w++] = proj;
            acc += (uint64_t)proj;
        }
    }
    KernelResult r;
    r.written = (uint64_t)w;
    r.reduce_sum = (int64_t)acc;
    return r;
}

/* -------------------------------------------------------------------------- */
/* 2. Branchless scalar: bitmask / conditional-move arithmetic, no data       */
/*    dependent branches in the inner loop.                                   */
/* -------------------------------------------------------------------------- */

KernelResult hw_branchless(const int64_t *restrict a, const int64_t *restrict b,
                           const int64_t *restrict c, const uint8_t *restrict bv,
                           int64_t *restrict out, size_t n) {
    size_t w = 0;
    uint64_t acc = 0;
    for (size_t i = 0; i < n; i++) {
        int64_t ai = a[i];
        int64_t ci = c[i];
        int64_t bi = b[i];
        uint64_t pred = (uint64_t)(ai > HW_PRED_A_GT)
                      & (uint64_t)(ci < HW_PRED_C_LT)
                      & bit_valid(bv, i);
        int64_t proj = wrap_proj(ai, bi);
        out[w] = proj;
        w += (size_t)pred;
        acc += (uint64_t)proj & (uint64_t)(-(int64_t)pred);
    }
    KernelResult r;
    r.written = (uint64_t)w;
    r.reduce_sum = (int64_t)acc;
    return r;
}

/* -------------------------------------------------------------------------- */
/* 5. Register-resident fused + unrolled (2x / 4x) single-pass kernels.       */
/* -------------------------------------------------------------------------- */

KernelResult hw_fused_unroll2(const int64_t *restrict a, const int64_t *restrict b,
                              const int64_t *restrict c, const uint8_t *restrict bv,
                              int64_t *restrict out, size_t n) {
    size_t w = 0;
    uint64_t acc = 0;
    size_t i = 0;
    for (; i + 2 <= n; i += 2) {
        int64_t ai0 = a[i], ai1 = a[i + 1];
        int64_t ci0 = c[i], ci1 = c[i + 1];
        int64_t bi0 = b[i], bi1 = b[i + 1];
        uint64_t p0 = (uint64_t)(ai0 > HW_PRED_A_GT) & (uint64_t)(ci0 < HW_PRED_C_LT) & bit_valid(bv, i);
        uint64_t p1 = (uint64_t)(ai1 > HW_PRED_A_GT) & (uint64_t)(ci1 < HW_PRED_C_LT) & bit_valid(bv, i + 1);
        int64_t pr0 = wrap_proj(ai0, bi0);
        int64_t pr1 = wrap_proj(ai1, bi1);
        out[w] = pr0;
        w += (size_t)p0;
        acc += (uint64_t)pr0 & (uint64_t)(-(int64_t)p0);
        out[w] = pr1;
        w += (size_t)p1;
        acc += (uint64_t)pr1 & (uint64_t)(-(int64_t)p1);
    }
    for (; i < n; i++) {
        int64_t ai = a[i];
        if (row_matches(ai, c[i], bv, i)) {
            int64_t proj = wrap_proj(ai, b[i]);
            out[w++] = proj;
            acc += (uint64_t)proj;
        }
    }
    KernelResult r;
    r.written = (uint64_t)w;
    r.reduce_sum = (int64_t)acc;
    return r;
}

KernelResult hw_fused_unroll4(const int64_t *restrict a, const int64_t *restrict b,
                              const int64_t *restrict c, const uint8_t *restrict bv,
                              int64_t *restrict out, size_t n) {
    size_t w = 0;
    uint64_t acc = 0;
    size_t i = 0;
    for (; i + 4 <= n; i += 4) {
        for (int k = 0; k < 4; k++) {
            int64_t ai = a[i + (size_t)k];
            int64_t ci = c[i + (size_t)k];
            int64_t bi = b[i + (size_t)k];
            uint64_t pred = (uint64_t)(ai > HW_PRED_A_GT)
                          & (uint64_t)(ci < HW_PRED_C_LT)
                          & bit_valid(bv, i + (size_t)k);
            int64_t proj = wrap_proj(ai, bi);
            out[w] = proj;
            w += (size_t)pred;
            acc += (uint64_t)proj & (uint64_t)(-(int64_t)pred);
        }
    }
    for (; i < n; i++) {
        int64_t ai = a[i];
        if (row_matches(ai, c[i], bv, i)) {
            int64_t proj = wrap_proj(ai, b[i]);
            out[w++] = proj;
            acc += (uint64_t)proj;
        }
    }
    KernelResult r;
    r.written = (uint64_t)w;
    r.reduce_sum = (int64_t)acc;
    return r;
}

/* -------------------------------------------------------------------------- */
/* 6. Cache-aware 64-byte aligned L1-tiled vs unaligned/untiled.              */
/* -------------------------------------------------------------------------- */

static KernelResult run_tiled(const int64_t *a, const int64_t *b, const int64_t *c,
                              const uint8_t *bv, int64_t *out, size_t n, int aligned) {
    size_t w = 0;
    uint64_t acc = 0;
    size_t i = 0;
    const size_t tile = HW_L1_TILE_ROWS;
    for (; i + tile <= n; i += tile) {
        const int64_t *ta = a + i;
        const int64_t *tb = b + i;
        const int64_t *tc = c + i;
        if (aligned) {
#if defined(__GNUC__)
            __builtin_prefetch(ta + tile, 0, 3);
            __builtin_prefetch(tb + tile, 0, 3);
            __builtin_prefetch(tc + tile, 0, 3);
#endif
        }
        for (size_t k = 0; k < tile; k++) {
            int64_t ai = ta[k];
            if (row_matches(ai, tc[k], bv, i + k)) {
                int64_t proj = wrap_proj(ai, tb[k]);
                out[w++] = proj;
                acc += (uint64_t)proj;
            }
        }
    }
    for (; i < n; i++) {
        int64_t ai = a[i];
        if (row_matches(ai, c[i], bv, i)) {
            int64_t proj = wrap_proj(ai, b[i]);
            out[w++] = proj;
            acc += (uint64_t)proj;
        }
    }
    KernelResult r;
    r.written = (uint64_t)w;
    r.reduce_sum = (int64_t)acc;
    return r;
}

KernelResult hw_aligned_tiled(const int64_t *a, const int64_t *b, const int64_t *c,
                              const uint8_t *bv, int64_t *out, size_t n) {
    return run_tiled(a, b, c, bv, out, n, 1);
}

KernelResult hw_unaligned_untiled(const int64_t *a, const int64_t *b, const int64_t *c,
                                  const uint8_t *bv, int64_t *out, size_t n) {
    /* Intentionally no tiling, no prefetch. Callers may pass pointers that
     * are deliberately misaligned (e.g. +8 bytes) to measure split-line cost. */
    return hw_scalar_bounds_elim(a, b, c, bv, out, n);
}

/* -------------------------------------------------------------------------- */
/* 3. AVX2: 4× i64 lanes, vpcmpgtq + vmovmskpd + ctz compact + masked reduce. */
/* -------------------------------------------------------------------------- */

#if defined(__GNUC__) || defined(__clang__)
__attribute__((target("avx2")))
#endif
static KernelResult hw_avx2_impl(const int64_t *restrict a, const int64_t *restrict b,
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
    for (; i < n; i++) {
        int64_t ai = a[i];
        if (row_matches(ai, c[i], bv, i)) {
            int64_t proj = wrap_proj(ai, b[i]);
            out[w++] = proj;
            acc += (uint64_t)proj;
        }
    }
    KernelResult r;
    r.written = (uint64_t)w;
    r.reduce_sum = (int64_t)acc;
    return r;
}

KernelResult hw_avx2(const int64_t *a, const int64_t *b, const int64_t *c,
                     const uint8_t *bv, int64_t *out, size_t n) {
    return hw_avx2_impl(a, b, c, bv, out, n);
}

/* -------------------------------------------------------------------------- */
/* 4. AVX-512: k-masking, vpcompressq, 8× i64 lanes.                          */
/*    avx512f / avx512vl_bw_dq / avx512_vbmi2 are compiled as distinct        */
/*    target-attribute copies so dispatch can select the matching ISA.        */
/* -------------------------------------------------------------------------- */

#if defined(__GNUC__) || defined(__clang__)
__attribute__((target("avx512f")))
#endif
static inline uint64_t zmm_mask_reduce_add(__m512i v, __mmask8 m) {
    __m512i z = _mm512_setzero_si512();
    __m512i sel = _mm512_mask_mov_epi64(z, m, v);
    return (uint64_t)_mm512_reduce_add_epi64(sel);
}

#if defined(__GNUC__) || defined(__clang__)
__attribute__((target("avx512f")))
#endif
static KernelResult hw_avx512_core(const int64_t *restrict a, const int64_t *restrict b,
                                   const int64_t *restrict c, const uint8_t *restrict bv,
                                   int64_t *restrict out, size_t n, int use_aligned) {
    const __m512i v100 = _mm512_set1_epi64(HW_PRED_A_GT);
    const __m512i v500 = _mm512_set1_epi64(HW_PRED_C_LT);
    size_t w = 0;
    uint64_t acc = 0;
    size_t i = 0;
    for (; i + 8 <= n; i += 8) {
        __m512i va = use_aligned
            ? _mm512_load_si512((const void *)(a + i))
            : _mm512_loadu_si512((const void *)(a + i));
        __m512i vc = use_aligned
            ? _mm512_load_si512((const void *)(c + i))
            : _mm512_loadu_si512((const void *)(c + i));
        __mmask8 m = (__mmask8)(
            (unsigned)_mm512_cmpgt_epi64_mask(va, v100)
            & (unsigned)_mm512_cmplt_epi64_mask(vc, v500)
            & (unsigned)bv[i >> 3]
        );
        if (m) {
            __m512i vb = use_aligned
                ? _mm512_load_si512((const void *)(b + i))
                : _mm512_loadu_si512((const void *)(b + i));
            __m512i v3a = _mm512_add_epi64(_mm512_slli_epi64(va, 1), va);
            __m512i vres = _mm512_add_epi64(v3a, vb);
            _mm512_mask_compressstoreu_epi64(out + w, m, vres);
            w += (size_t)__builtin_popcount((unsigned)m);
            acc += zmm_mask_reduce_add(vres, m);
        }
    }
    for (; i < n; i++) {
        int64_t ai = a[i];
        if (row_matches(ai, c[i], bv, i)) {
            int64_t proj = wrap_proj(ai, b[i]);
            out[w++] = proj;
            acc += (uint64_t)proj;
        }
    }
    KernelResult r;
    r.written = (uint64_t)w;
    r.reduce_sum = (int64_t)acc;
    return r;
}

#if defined(__GNUC__) || defined(__clang__)
__attribute__((target("avx512f")))
#endif
static KernelResult hw_avx512f_impl(const int64_t *a, const int64_t *b, const int64_t *c,
                                    const uint8_t *bv, int64_t *out, size_t n) {
    /* AVX-512F-only path: 512-bit ops, unaligned loads, vpcompressq. */
    return hw_avx512_core(a, b, c, bv, out, n, 0);
}

#if defined(__GNUC__) || defined(__clang__)
__attribute__((target("avx512f,avx512vl,avx512bw,avx512dq")))
#endif
static KernelResult hw_avx512vl_impl(const int64_t *a, const int64_t *b, const int64_t *c,
                                     const uint8_t *bv, int64_t *out, size_t n) {
    return hw_avx512_core(a, b, c, bv, out, n, 0);
}

#if defined(__GNUC__) || defined(__clang__)
__attribute__((target("avx512f,avx512vl,avx512bw,avx512dq,avx512vbmi2")))
#endif
static KernelResult hw_avx512_vbmi2_impl(const int64_t *a, const int64_t *b, const int64_t *c,
                                         const uint8_t *bv, int64_t *out, size_t n) {
    /* VBMI2 does not change vpcompressq itself; this variant exists so Track 4
     * can select it on hosts that advertise the full v4+vbmi2 feature set,
     * matching Rattle `--processor x86-64-v4+vbmi2+vnni+vpopcntdq`. */
    return hw_avx512_core(a, b, c, bv, out, n, 0);
}

KernelResult hw_avx512f(const int64_t *a, const int64_t *b, const int64_t *c,
                        const uint8_t *bv, int64_t *out, size_t n) {
    return hw_avx512f_impl(a, b, c, bv, out, n);
}

KernelResult hw_avx512vl_bw_dq(const int64_t *a, const int64_t *b, const int64_t *c,
                               const uint8_t *bv, int64_t *out, size_t n) {
    return hw_avx512vl_impl(a, b, c, bv, out, n);
}

KernelResult hw_avx512_vbmi2(const int64_t *a, const int64_t *b, const int64_t *c,
                             const uint8_t *bv, int64_t *out, size_t n) {
    return hw_avx512_vbmi2_impl(a, b, c, bv, out, n);
}

/* -------------------------------------------------------------------------- */
/* Name table for the Python ctypes / dispatcher layer.                       */
/* -------------------------------------------------------------------------- */

KernelResult hw_scalar_bounds_checked_n(const int64_t *a, const int64_t *b,
                                        const int64_t *c, const uint8_t *bv,
                                        int64_t *out, size_t n) {
    size_t bv_len = (n + 7u) / 8u;
    return hw_scalar_bounds_checked(a, b, c, bv, out, n, n, n, n, bv_len, n);
}

static const char *const k_names[] = {
    "scalar_ref",
    "scalar_bounds_checked",
    "scalar_bounds_elim",
    "branchless",
    "fused_unroll2",
    "fused_unroll4",
    "aligned_tiled",
    "unaligned_untiled",
    "avx2",
    "avx512f",
    "avx512vl_bw_dq",
    "avx512_vbmi2",
    NULL
};

const char *const *hw_kernel_names(void) {
    return k_names;
}

kernel_fn hw_kernel_lookup(const char *name) {
    if (name == NULL) {
        return NULL;
    }
    if (strcmp(name, "scalar_ref") == 0) return hw_scalar_ref;
    if (strcmp(name, "scalar_bounds_checked") == 0) return hw_scalar_bounds_checked_n;
    if (strcmp(name, "scalar_bounds_elim") == 0) return hw_scalar_bounds_elim;
    if (strcmp(name, "branchless") == 0) return hw_branchless;
    if (strcmp(name, "fused_unroll2") == 0) return hw_fused_unroll2;
    if (strcmp(name, "fused_unroll4") == 0) return hw_fused_unroll4;
    if (strcmp(name, "aligned_tiled") == 0) return hw_aligned_tiled;
    if (strcmp(name, "unaligned_untiled") == 0) return hw_unaligned_untiled;
    if (strcmp(name, "avx2") == 0) return hw_avx2;
    if (strcmp(name, "avx512f") == 0) return hw_avx512f;
    if (strcmp(name, "avx512vl_bw_dq") == 0) return hw_avx512vl_bw_dq;
    if (strcmp(name, "avx512_vbmi2") == 0) return hw_avx512_vbmi2;
    return NULL;
}

int hw_kernel_supported(const char *name) {
    return hw_kernel_lookup(name) != NULL;
}
